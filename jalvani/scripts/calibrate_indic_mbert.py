"""Accept mBERT class-score adjustment only when validation improves out of fold."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core import LABELS, ROOT, RUNS, save
from backend.indic import INTERNAL, read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics

GRID = [np.exp([0,a,b]) for a,b in product((-.6,-.3,0,.3,.6),repeat=2)]
CLASSES = np.array(LABELS)

def classify(probs, scale):
    return CLASSES[(probs*scale).argmax(1)]

def score(y,p):
    return f1_score(y,p,labels=LABELS,average="macro",zero_division=0),accuracy_score(y,p)

def fit(probs,y):
    return max(GRID,key=lambda scale:(*score(y,classify(probs,scale)),-np.abs(np.log(scale)).sum()))

def main():
    report=json.loads(RESULT.read_text(encoding="utf-8"))
    mbert=next(r for r in report["models"] if r["name"]=="mBERT")
    raw=json.loads((RUNS/(mbert["members"][0]+".json")).read_text(encoding="utf-8"))
    model=Replacement(raw)
    validation=read_split("Validation")
    truth=validation.label.map(INTERNAL).to_numpy()
    with training_slot():
        probs=model.predict_proba(validation.text)
        oof=np.empty_like(truth)
        folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
        for train,check in folds.split(probs,truth,validation.semantic_group_id):
            oof[check]=classify(probs[check],fit(probs[train],truth[train]))
        raw_score=score(truth,classify(probs,np.ones(3)))
        oof_score=score(truth,oof)
        scale=fit(probs,truth)
        fit_score=score(truth,classify(probs,scale))
        adopted=all(a>r for a,r in zip(oof_score,raw_score)) and all(a>=r for a,r in zip(fit_score,raw_score))
        record=dict(id=raw["id"],validation_raw=raw_score,validation_out_of_fold=oof_score,
                    validation_adjusted=fit_score,scale=scale.tolist(),adopted=adopted)
        if adopted:
            test=read_split("Internal test")
            record["before_adjustment"]={k:mbert[k] for k in ("Validation","Internal test")}
            mbert.update(decision_scale=scale.tolist(),Validation=metrics(validation,classify(probs,scale)),
                         **{"Internal test":metrics(test,classify(model.predict_proba(test.text),scale))})
            save(RESULT,report)
        save(ROOT/"research/mbert-calibration.json",record)
        print(record,flush=True)

if __name__=="__main__":
    main()
