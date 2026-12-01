"""Run the reusable JALVANI AI examiner training and prediction workflow."""
import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
MODELS = {
    "indicbert": ("IndicBERT v2 weighted",4e-5),
    "muril": ("MuRIL weighted",4e-5),
    "xlmr": ("XLM-R weighted",2e-5),
    "mbert": ("mBERT",3e-5),
    "mdeberta": ("mDeBERTa NLI",1.6e-5),
}

def configure(workspace):
    os.environ["GWSD_STORAGE"]=str(workspace.resolve())

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def fitting(args):
    from backend.core import DATA, LABELS, RUNS, save
    from backend.examiner_data import prepare
    from backend.indic import INTERNAL
    from backend.replacements import Replacement
    from backend.worker_lock import training_slot
    from scripts.evaluate_indic_transformers import metrics
    from train_replacements import train_one

    workspace=args.workspace.resolve()
    for directory in ("datasets","experiments","models","logs","research"):
        (workspace/directory).mkdir(parents=True,exist_ok=True)
    frame=prepare(args.train,args.validation)
    path=DATA/"examiner.json"
    if path.exists():
        raise ValueError("Choose a new workspace for each training run.")
    frame.to_json(path,orient="table",force_ascii=False)
    print(frame.groupby(["split","language","label"]).size().to_string(),flush=True)
    validation=frame[frame.split=="validation"].copy()
    validation["label"]=validation.label.map({v:k for k,v in INTERNAL.items()})
    started=time.time()
    for key in dict.fromkeys(args.models):
        name,lr=MODELS[key]
        options=dict(seeds=[42],epochs=args.epochs,length=args.length,lr=lr,batch=args.batch,
                     accumulation=args.accumulation,patience=2,validation_only=True,
                     examiner_training_only=True,weight_power=.5,label_smoothing=.03,device=args.device,
                     warmup=.08,weight_decay=.02,freeze_lower_layers=4,scheduler="cosine")
        if key == "mdeberta":
            from transformers import AutoConfig
            from scripts.train_indic_nli import BASE, CLAIM
            config=AutoConfig.from_pretrained(BASE)
            order={label.lower():int(index) for index,label in config.id2label.items()}
            options.update(hypothesis=CLAIM,initial_label_order=[order[k] for k in ("entailment","contradiction","neutral")],
                           precision="fp32",attention="eager",freeze_lower_layers=6)
        train_one(name,path.name,options=options)
    records=[read(p) for p in RUNS.glob("*.json")]
    records=[r for r in records if r["start"]>=started and r["status"]=="READY"]
    if not records:
        raise RuntimeError("No model finished successfully. See the workspace experiment records.")
    classes=np.array(LABELS)
    with training_slot():
        outputs={r["id"]:Replacement(r).predict_proba(validation.text) for r in records}
    candidates=[]
    for size in range(1,len(records)+1):
        for chosen in combinations(records,size):
            ids=[r["id"] for r in chosen]
            probabilities=np.mean([outputs[uid] for uid in ids],axis=0)
            report=metrics(validation,classes[probabilities.argmax(1)])
            candidates.append(dict(ids=ids,models=[r["model"] for r in chosen],validation=report))
    best=max(candidates,key=lambda row:(row["validation"]["Overall"]["macro_f1"],
                                        min(v["macro_f1"] for k,v in row["validation"].items() if k!="Overall"),
                                        row["validation"]["Overall"]["accuracy"],-len(row["ids"])))
    save(workspace/"selection.json",dict(selected=best,comparisons=candidates))
    print(json.dumps(best,indent=2),flush=True)

def predicting(args):
    from backend.examiner_data import normalize
    from backend.indic_release import transformer_labels
    from backend.submission import MAX_BYTES, export
    selection=read(args.workspace.resolve()/"selection.json")["selected"]
    if args.input.resolve()==args.output.resolve():
        raise ValueError("Input and output must be different.")
    with args.input.open("rb") as file:
        payload=file.read(MAX_BYTES+1)
    output=export(payload,lambda texts,progress=None:transformer_labels(selection["ids"],[normalize(text) for text in texts]),args.label_format)
    with args.output.open("xb") as file:
        file.write(output)
    print(args.output.resolve())

def scoring(args):
    import pandas as pd
    from backend.core import DATA
    from backend.examiner_data import group, read_labeled
    from backend.indic import INTERNAL
    from backend.indic_release import transformer_labels
    from scripts.evaluate_indic_transformers import metrics

    selection=read(args.workspace.resolve()/"selection.json")["selected"]
    earlier=pd.read_json(DATA/"examiner.json",orient="table").drop(columns="guid")
    held=read_labeled(args.test).assign(split="test")
    if set(held.label)!={"AGREE","DISAGREE","NEUTRAL"}:
        raise ValueError("The test set must contain all three labels for this Macro-F1 comparison.")
    checks=group(pd.concat((earlier,held),ignore_index=True))
    if (checks.groupby("guid").split.agg(lambda labels:"test" in set(labels) and len(set(labels))>1)).any():
        raise ValueError("The test set overlaps with training or validation by source group or duplicate text.")
    predictions=np.asarray(transformer_labels(selection["ids"],held.text.tolist()))
    held["label"]=held.label.map({v:k for k,v in INTERNAL.items()})
    payload=json.dumps(metrics(held,predictions),indent=2,ensure_ascii=False)
    if args.output:
        with args.output.open("x",encoding="utf-8") as file:
            file.write(payload+"\n")
    print(payload)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="mode",required=True)
    train=commands.add_parser("train")
    train.add_argument("--train",type=Path,required=True)
    train.add_argument("--validation",type=Path)
    train.add_argument("--workspace",type=Path,required=True)
    train.add_argument("--models",nargs="+",choices=MODELS,default=["indicbert","muril","xlmr"])
    train.add_argument("--epochs",type=int,choices=range(1,13),default=4)
    train.add_argument("--length",type=int,choices=(112,128,192,224),default=192)
    train.add_argument("--batch",type=int,choices=(2,4,6,8),default=6)
    train.add_argument("--accumulation",type=int,choices=(1,2,3,4),default=3)
    train.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    pred=commands.add_parser("predict")
    pred.add_argument("--workspace",type=Path,required=True)
    pred.add_argument("--input",type=Path,required=True)
    pred.add_argument("--output",type=Path,required=True)
    pred.add_argument("--label-format",choices=("Submission","Indic archive","Original"),default="Submission")
    score=commands.add_parser("score")
    score.add_argument("--workspace",type=Path,required=True)
    score.add_argument("--test",type=Path,required=True)
    score.add_argument("--output",type=Path)
    args=parser.parse_args()
    configure(args.workspace)
    if args.mode=="train":
        fitting(args)
    elif args.mode=="predict":
        predicting(args)
    else:
        scoring(args)

if __name__=="__main__":
    main()
