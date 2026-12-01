"""Compare same-family checkpoint averages before evaluating cross-dataset transfer."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import LABELS, ROOT, RUNS, save
from backend.indic import INTERNAL, read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics

FAMILIES=("IndicBERT v2 weighted","MuRIL weighted","XLM-R weighted")
LABEL_ARRAY=np.array(LABELS)
REPORT=ROOT/"research/indic-checkpoint-pools.json"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rank(record):
    return record["validation"]["macro avg"]["f1-score"]

def measure(y,pred):
    return (f1_score(y,pred,labels=LABELS,average="macro",zero_division=0),accuracy_score(y,pred))

def main():
    original=read(RESULT)
    existing={r["name"]:r for r in original["models"]}
    all_runs=[read(file) for file in RUNS.glob("*.json")]
    validation=read_split("Validation")
    truth=validation.label.map(INTERNAL).to_numpy()
    splitter=StratifiedGroupKFold(5,shuffle=True,random_state=42)
    folds=list(splitter.split(validation,truth,validation.semantic_group_id))
    entries=[]
    audit={}
    test=None
    with training_slot():
        for name in FAMILIES:
            runs=[r for r in all_runs if r.get("model")==name and r.get("status")=="READY"
                  and r.get("dataset","").startswith("Indic-verified-")]
            baseline_id=existing[name]["members"][0]
            baseline=next(r for r in runs if r["id"]==baseline_id)
            others=sorted((r for r in runs if r["id"]!=baseline_id),key=rank,reverse=True)
            trials=[baseline,*others[:3]]
            val_probs=[Replacement(r).predict_proba(validation.text) for r in trials]
            pool=[tuple(range(len(trials)))]+list(combinations(range(len(trials)),2))
            pool=list(dict.fromkeys(p for p in pool if len(p)>=2))
            model_preds={p:LABEL_ARRAY[np.mean([val_probs[i] for i in p],axis=0).argmax(1)] for p in pool}
            baseline_pred=LABEL_ARRAY[val_probs[0].argmax(1)]
            if not model_preds:
                continue
            oof=np.empty_like(truth)
            for fit,check in folds:
                winner=max(pool,key=lambda p:measure(truth[fit],model_preds[p][fit]))
                oof[check]=model_preds[winner][check]
            best=max(pool,key=lambda p:measure(truth,model_preds[p]))
            raw=measure(truth,baseline_pred)
            fitted=measure(truth,model_preds[best])
            held_validation=measure(truth,oof)
            adopted=held_validation[0]>raw[0] and held_validation[1]>=raw[1] and fitted[0]>raw[0] and fitted[1]>=raw[1]
            audit[name]=dict(baseline=raw,validation=fitted,out_of_fold=held_validation,adopted=adopted)
            print(name,audit[name],flush=True)
            if adopted:
                if test is None:
                    test=read_split("Internal test")
                selected=[trials[i] for i in best]
                hp=LABEL_ARRAY[np.mean([Replacement(r).predict_proba(test.text) for r in selected],axis=0).argmax(1)]
                entries.append(dict(name=name.replace(" weighted","")+" checkpoint average",
                     uid="pool-"+{"IndicBERT v2 weighted":"indicbert","XLM-R weighted":"xlmr","MuRIL weighted":"muril"}[name],
                     kind="checkpoint-pool",members=[r["id"] for r in selected],
                     Validation=metrics(validation,model_preds[best]),**{"Internal test":metrics(test,hp)}))
    original["models"]=[r for r in original["models"] if r.get("kind")!="checkpoint-pool"]+entries
    save(RESULT,original)
    save(REPORT,dict(families=audit))
if __name__=="__main__":
    main()
