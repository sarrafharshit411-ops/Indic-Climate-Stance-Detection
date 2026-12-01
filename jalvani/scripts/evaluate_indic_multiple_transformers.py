"""Select multilingual ensemble composition on grouped validation before test scoring."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import LABELS, ROOT, RUNS, save
from backend.indic import INTERNAL, read_split
from backend.indic_ensemble import ensemble_scores, features
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics

AUDIT=ROOT/"research/indic-multiple-transformers.json"
NAME="Cross-validated transformer ensemble"
NLI="mDeBERTa NLI"
CLASSES=np.asarray(LABELS)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def measure(truth,pred):
    return dict(macro_f1=f1_score(truth,pred,labels=LABELS,average="macro",zero_division=0),
                accuracy=accuracy_score(truth,pred))

def order(row):
    s=row["grouped_validation"]
    return s["macro_f1"],s["accuracy"],-len(row["members"])

def fit_stack(inputs,labels,c):
    model=LogisticRegression(C=c,max_iter=500,class_weight="balanced",random_state=42)
    model.fit(features(inputs),labels)
    if list(model.classes_)!=LABELS:
        raise ValueError("Unexpected stacking label order.")
    return dict(coef=model.coef_.tolist(),intercept=model.intercept_.tolist())

def main():
    report=read(RESULT)
    catalog={r["name"]:r for r in report["models"]}
    incumbent=catalog["Validation-tuned transformer ensemble"]
    trial_records=[read(p) for p in RUNS.glob("*.json")]
    nli_by_family={}
    diverse=[catalog[n]["members"][0] for n in ("IndicBERT v2 weighted","MuRIL weighted","XLM-R weighted","mBERT")]
    for name in (NLI,"XLM-R NLI"):
        runs=[r for r in trial_records if r.get("model")==name and r.get("dataset","").startswith("Indic-verified-")
              and r.get("status")=="READY"]
        if runs:
            nli_by_family[name]=max(runs,key=lambda r:r["validation"]["macro avg"]["f1-score"])
            diverse.append(nli_by_family[name]["id"])
    nli=nli_by_family.get(NLI)
    validation=read_split("Validation")
    truth=validation.label.map(INTERNAL).to_numpy()
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(validation,truth,validation.semantic_group_id))
    candidates=[]
    memo={}
    test_memo={}
    def evaluate(uid, frame, cache):
        if uid not in cache:
            cache[uid]=Replacement(read(RUNS/(uid+".json"))).predict_proba(frame.text)
        return cache[uid]
    def args(entry):
        return {k:entry.get(k) for k in ("weights","scale","stack")}
    def fixed(title, members, weights, scale):
        inputs=[evaluate(uid,validation,memo) for uid in members]
        predictions=CLASSES[ensemble_scores(inputs,weights,scale).argmax(1)]
        score=measure(truth,predictions)
        return dict(title=title,members=members,weights=weights,scale=scale,
                    grouped_validation=score,validation=score)
    base_pairs=[(uid,w) for uid,w in zip(incumbent["members"],incumbent["weights"],strict=True) if w]
    base_ids=[uid for uid,w in base_pairs]
    base_weights=[w for uid,w in base_pairs]
    with training_slot():
        baseline=fixed("Existing ensemble",base_ids,base_weights,incumbent["scale"])
        for uid in diverse:
            if uid in base_ids:
                continue
            for extra in (.5,1.0,2.0):
                candidates.append(fixed("Existing model blend plus "+read(RUNS/(uid+".json"))["model"],
                                        [*base_ids,uid],[*base_weights,extra],incumbent["scale"]))
        checkpoint_pool=catalog.get("IndicBERT v2 checkpoint average",{}).get("members",[])
        extras=[uid for uid in checkpoint_pool if uid not in base_ids]
        if extras:
            candidates.append(fixed("IndicBERT checkpoint average with MuRIL", [*base_ids,*extras],
                                     [*base_weights]+[.5]*len(extras),incumbent["scale"]))
            if nli:
                candidates.append(fixed("IndicBERT checkpoint average with MuRIL and NLI",
                                         [*base_ids,*extras,nli["id"]],
                                         [*base_weights]+[.5]*len(extras)+[1.0],incumbent["scale"]))
        candidates.append(fixed("Equal-weight diverse encoders",diverse,[1]*len(diverse),None))
        candidates.append(fixed("Indic-first weighted encoders",diverse,[3,2]+[.5]*(len(diverse)-2),incumbent["scale"]))
        sets=[diverse,diverse[:2]+diverse[4:]]
        for members in sets:
            inputs=np.array([evaluate(uid,validation,memo) for uid in members])
            for c in (.05,.25,1.0):
                pred=np.empty_like(truth)
                for fit,check in folds:
                    beta=fit_stack(inputs[:,fit],truth[fit],c)
                    pred[check]=CLASSES[ensemble_scores(inputs[:,check],stack=beta).argmax(1)]
                coefficients=fit_stack(inputs,truth,c)
                full=CLASSES[ensemble_scores(inputs,stack=coefficients).argmax(1)]
                candidates.append(dict(title="Regularized stack",members=members,c=c,stack=coefficients,
                                       grouped_validation=measure(truth,pred),validation=measure(truth,full)))
        selected=max(candidates,key=order)
        baseline_score=baseline["grouped_validation"]
        score=selected["grouped_validation"]
        promoted=(score["macro_f1"]>baseline_score["macro_f1"]
                  and score["accuracy"]>=baseline_score["accuracy"]-.01
                  and selected["validation"]["macro_f1"]>=baseline_score["macro_f1"])
        test=read_split("Internal test")
        models=[r for r in report["models"] if r.get("uid")!="grouped-ensemble" and r["name"] not in nli_by_family]
        val_labels=CLASSES[ensemble_scores([evaluate(uid,validation,memo) for uid in selected["members"]],
                                         **args(selected)).argmax(1)]
        predictions=CLASSES[ensemble_scores([evaluate(uid,test,test_memo) for uid in selected["members"]],
                                           **args(selected)).argmax(1)]
        entry=dict(name=NAME,uid="grouped-ensemble",kind="grouped-ensemble",members=selected["members"],
                   eligible_default=promoted,grouped_validation=score,**args(selected),
                   Validation=metrics(validation,val_labels),**{"Internal test":metrics(test,predictions)})
        models=[r for r in models if r.get("uid")!="earlier-nli-blend"]
        archived=ROOT/"research/indic-multiple-transformers-first-checkpoint.json"
        if archived.is_file():
            earlier=read(archived)
            if any(earlier.get(key)!=entry.get(key) for key in ("members","weights","scale","stack")):
                earlier.update(name="Earlier mDeBERTa blend",uid="earlier-nli-blend",eligible_default=False)
                models.append(earlier)
        models.append(entry)
        for name, chosen in nli_by_family.items():
            uid=chosen["id"]
            models.append(dict(name=name,members=[uid],config=chosen["config"],
                Validation=metrics(validation,CLASSES[evaluate(uid,validation,memo).argmax(1)]),
                **{"Internal test":metrics(test,CLASSES[evaluate(uid,test,test_memo).argmax(1)])}))
    report["models"]=models
    save(RESULT,report)
    save(AUDIT,dict(baseline=baseline,selected=selected,candidates=candidates,promoted=promoted,
                    nli_trials=[r["id"] for r in nli_by_family.values()],test=entry["Internal test"]))
    print("Grouped validation",score,"baseline",baseline_score,"selected",selected["title"],flush=True)
    print("Validation",entry["Validation"]["Overall"],"Internal test",entry["Internal test"]["Overall"],flush=True)
    print("Promoted",promoted,flush=True)

if __name__=="__main__":
    main()
