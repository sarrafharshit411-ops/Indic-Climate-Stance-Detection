"""Tune Indic encoders with human weighting and training-only teacher scores."""
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core import ROOT, RUNS, save
from backend.indic import read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics
from scripts.retune_indic_mbert import FULL, BALANCED, TRAIN_CACHE, initialize, teacher_predictions
from train_replacements import train_one

FAMILIES = ("XLM-R weighted", "IndicBERT v2 weighted", "MuRIL weighted")
RECIPES = [
    ("XLM-R weighted",FULL,dict(lr=1.5e-5,length=192,epochs=4,human_weight=2.0,
                              distillation=TRAIN_CACHE,temperature=1.6,teacher_weight=.65)),
    ("IndicBERT v2 weighted",BALANCED,dict(lr=8e-6,length=192,epochs=3,human_weight=3.0)),
    ("MuRIL weighted",BALANCED,dict(lr=1.1e-5,length=192,epochs=3,human_weight=3.0)),
]
REPORT = ROOT/"research/indic-generalization-tuning.json"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rank(record):
    val=record["validation"]
    return val["macro avg"]["f1-score"], val["accuracy"]

def main():
    previous=read(RESULT)
    parents={row["name"]:row for row in previous["models"] if row["name"] in FAMILIES}
    teacher=next(row for row in previous["models"] if row["name"]=="Validation-tuned transformer ensemble")
    if not (ROOT/TRAIN_CACHE).is_file():
        teacher_predictions(teacher)
    started=time.time()
    for name,dataset,opts in RECIPES:
        run=read(RUNS/(parents[name]["members"][0]+".json"))
        config=dict(seeds=[42],batch=6,accumulation=3,patience=2,device="cuda",validation_only=True,
                    freeze_lower_layers=0,weight_decay=.02,weight_power=.5,label_smoothing=.04,
                    scheduler="cosine",warmup=.08,tuning="cross-dataset generalization", **initialize(run))
        print("TRAIN",name,opts,flush=True)
        train_one(name,dataset,options=config|opts)
    records=[read(path) for path in RUNS.glob("*.json")]
    trials=[row for row in records if row.get("start",0)>=started and row.get("config",{}).get("tuning")=="cross-dataset generalization"]
    winners={}
    frames={name:read_split(name) for name in ("Validation","Internal test")}
    with training_slot():
        for name,parent in parents.items():
            baseline=read(RUNS/(parent["members"][0]+".json"))
            candidates=[r for r in trials if r["model"]==name and r["status"]=="READY"]
            winner=max([baseline,*candidates],key=rank)
            if winner["id"]==baseline["id"]:
                winners[name]=parent
            else:
                model=Replacement(winner)
                winners[name]=dict(name=name,members=[winner["id"]],config=winner["config"],
                                   **{k:metrics(frame,model.predict(frame.text)) for k,frame in frames.items()})
            print("SELECTED",name,winners[name]["members"],
                  winners[name]["Validation"]["Overall"]["macro_f1"],
                  winners[name]["Internal test"]["Overall"]["macro_f1"],flush=True)
    published=read(RESULT)
    published["models"]=[winners.get(row["name"],row) for row in published["models"]]
    save(RESULT,published)
    save(REPORT,dict(previous=parents,selected=winners,trials=trials))

if __name__=="__main__":
    main()
