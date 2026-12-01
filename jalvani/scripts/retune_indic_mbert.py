"""Improve standalone mBERT using supervised adaptation and train-only distillation."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, ROOT, RUNS, dataset, save
from backend.indic import read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics
from train_replacements import train_one

FULL = "Indic-verified-full.json"
BALANCED = "Indic-verified-balanced.json"
HUMAN = "Indic-verified-human.json"
TUNING = ROOT / "research/mbert-retuning.json"
TRAIN_CACHE = "research/mbert-teacher-training.npz"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rank(row):
    val=row["validation"]
    return val["macro avg"]["f1-score"],val["accuracy"]

def ready_runs():
    rows=[read(p) for p in RUNS.glob("*.json")]
    return [r for r in rows if r.get("model")=="mBERT" and r.get("dataset","").startswith("Indic-verified-") and r["status"]=="READY"]

def train_trial(data_name, **overrides):
    defaults=dict(seeds=[42], batch=6, accumulation=3, patience=2, device="cuda", validation_only=True,
                  lr=2e-5, epochs=4, length=192, warmup=.08, scheduler="cosine", weight_decay=.02,
                  weight_power=.5, label_smoothing=.03, freeze_lower_layers=0, tuning="mBERT adaptation")
    print("START",data_name,overrides,flush=True)
    return train_one("mBERT",data_name,options=defaults|overrides)

def initialize(row):
    return dict(base=str(Path(row["checkpoint"])/str(row["config"]["seeds"][0])),parent_run=row["id"])

def teacher_predictions(ensemble):
    texts=dataset(FULL).query("split == 'train'").text.tolist()
    outputs=[]
    weights=[]
    with training_slot():
        for member, weight in zip(ensemble["members"],ensemble["weights"],strict=True):
            if weight:
                outputs.append(Replacement(read(RUNS/(member+".json"))).predict_proba(texts))
                weights.append(weight)
                torch.cuda.empty_cache()
    scores=np.log(np.clip(np.average(outputs,axis=0,weights=weights),1e-8,1))
    np.savez_compressed(ROOT/TRAIN_CACHE,scores=scores,dataset_sha256=hashlib.sha256((DATA/FULL).read_bytes()).hexdigest())
    print("Teacher distributions for training rows only",len(texts),flush=True)

def main():
    original=read(RESULT)
    baseline=next(r for r in original["models"] if r["name"]=="mBERT")
    teacher=next(r for r in original["models"] if r["name"]=="Validation-tuned transformer ensemble")
    seed_run=read(RUNS/(baseline["members"][0]+".json"))
    started=time.time()
    train_trial(BALANCED,**initialize(seed_run),lr=2.2e-5,human_weight=2.0,epochs=4)
    teacher_predictions(teacher)
    train_trial(FULL,**initialize(seed_run),lr=1.7e-5,human_weight=2.0,epochs=4,
                distillation=TRAIN_CACHE,temperature=1.6,teacher_weight=.65,
                teacher_ids=[m for m,w in zip(teacher["members"],teacher["weights"]) if w])
    parent=max(ready_runs(),key=rank)
    train_trial(HUMAN,**initialize(parent),lr=9e-6,human_weight=1.0,epochs=3,length=224)
    candidates=ready_runs()
    winner=max(candidates,key=rank)
    if winner["id"]==baseline["members"][0]:
        result=baseline
    else:
        model=Replacement(winner)
        result=dict(name="mBERT",members=[winner["id"]],config=winner["config"],dataset=winner["dataset"])
        with training_slot():
            for split in ("Validation","Internal test"):
                frame=read_split(split)
                result[split]=metrics(frame,model.predict(frame.text))
        original["models"]=[result if r["name"]=="mBERT" else r for r in original["models"]]
        save(RESULT,original)
    trials=[r for r in candidates if r["start"]>=started]
    save(TUNING,dict(baseline=baseline,selected=result,trials=trials))
    print("SELECTED",winner["id"],result["Validation"],result["Internal test"],flush=True)

if __name__=="__main__":
    main()
