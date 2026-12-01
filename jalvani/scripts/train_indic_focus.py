"""Target Hindi and Neutral using labeled training rows only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pandas import MultiIndex

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, LABELS, ROOT, RUNS, dataset, save
from scripts.evaluate_indic_transformers import RESULT
from scripts.retune_indic_mbert import FULL, BALANCED, HUMAN, TRAIN_CACHE, initialize, teacher_predictions
from train_replacements import train_one

FAMILIES=("IndicBERT v2 weighted","MuRIL weighted","mDeBERTa NLI")
RECIPES={
    "IndicBERT v2 weighted": ("balanced",BALANCED,dict(lr=5e-6,length=160,epochs=3,freeze_lower_layers=6)),
    "MuRIL weighted": ("balanced",BALANCED,dict(lr=6e-6,length=160,epochs=3,freeze_lower_layers=6)),
    "mDeBERTa NLI": ("human",HUMAN,dict(lr=7e-6,length=160,epochs=3,freeze_lower_layers=6,
                                      precision="fp32",attention="eager")),
}

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def create(tag,name,predictions,full_index):
    frame=dataset(name)
    training=frame.split.eq("train")
    train=frame.loc[training]
    idx=full_index.get_indexer(MultiIndex.from_frame(train[["original_id","language","text"]]))
    if (idx<0).any():
        raise ValueError("Missing a teacher score for a training row.")
    hard=train.label.eq("NEUTRAL").to_numpy() & (predictions[idx]==LABELS.index("AGREE"))
    human=train.source.eq("Human-labelled").to_numpy()
    hindi=train.language.eq("Hindi").to_numpy()
    confidence=np.where(hard & human,1.45,1.)
    weights=np.where(train.label.eq("NEUTRAL"),1.35,1.)*np.where(hindi,1.18,1.)*confidence
    frame["focus_weight"]=1.
    frame.loc[training,"focus_weight"]=weights
    target=DATA/f"Indic-verified-focus-{tag}.json"
    frame.to_json(target,orient="table",force_ascii=False)
    sample=dict(difficult_human_neutral=int((hard & human).sum()),num_train=len(train),
                hindi=int(hindi.sum()),neutral=int(train.label.eq("NEUTRAL").sum()),
                max_weight=float(weights.max()),splits=frame.split.value_counts().to_dict())
    print(target.name,sample,flush=True)
    return target.name,sample

def main():
    manifest=read(RESULT)
    base={row["name"]:row for row in manifest["models"]}
    ensemble=base["Validation-tuned transformer ensemble"]
    if not (ROOT/TRAIN_CACHE).is_file():
        teacher_predictions(ensemble)
    with np.load(ROOT/TRAIN_CACHE,allow_pickle=False) as cache:
        if cache["dataset_sha256"].item()!=hashlib.sha256((DATA/FULL).read_bytes()).hexdigest():
            raise ValueError("Teacher scores do not match the source training data.")
        prediction=cache["scores"].argmax(1)
    full=dataset(FULL).query("split=='train'")
    full_index=MultiIndex.from_frame(full[["original_id","language","text"]])
    if not full_index.is_unique or len(prediction)!=len(full_index):
        raise ValueError("Invalid teacher cache alignment.")
    prepared={}
    for name in FAMILIES:
        tag,file,recipe=RECIPES[name]
        if tag not in prepared:
            prepared[tag]=create(tag,file,prediction,full_index)
        parent=read(RUNS/(base[name]["members"][0]+".json"))
        start=initialize(parent)
        if parent["config"].get("hypothesis"):
            start["hypothesis"]=parent["config"]["hypothesis"]
        ok=train_one(name,prepared[tag][0],options=dict(seeds=[42],batch=8,accumulation=2,
              validation_only=True,device="cuda",patience=2,warmup=.08,weight_decay=.02,
              weight_power=.25,label_smoothing=.02,scheduler="cosine",tuning="Hindi and Neutral",
              example_weight_column="focus_weight",**start,**recipe))
        print(name,"READY" if ok else "FAILED",flush=True)
    save(ROOT/"research/indic-focus-data.json",dict(prepared={k:v[1] for k,v in prepared.items()},
          teacher_members=[member for member,w in zip(ensemble["members"],ensemble["weights"]) if w]))

if __name__=="__main__":
    main()
