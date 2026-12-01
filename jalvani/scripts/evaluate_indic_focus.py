"""Select the focused ensemble on validation, then score the frozen candidate."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import LABELS, ROOT, RUNS, save
from backend.indic import INTERNAL, read_split
from backend.indic_ensemble import ensemble_scores
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics
from scripts.evaluate_indic_multiple_transformers import measure
from scripts.train_indic_focus import FAMILIES

OUT=ROOT/"research/indic-focus-results.json"
UID="focus-ensemble"
CLASSES=np.array(LABELS)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def rank(run):
    r=run["validation"]
    return r["macro avg"]["f1-score"],r["accuracy"]

def neutral_recall(scored):
    index=LABELS.index("NEUTRAL")
    row=scored["confusion"][index]
    return row[index]/sum(row) if sum(row) else 0

def main():
    report=read(RESULT)
    catalog={row["name"]:row for row in report["models"]}
    anchored=[catalog[n] for n in ("Validation-tuned transformer ensemble","Cross-validated transformer ensemble")
              if catalog[n].get("weights")]
    model_runs=[read(path) for path in RUNS.glob("*.json")]
    valid=[r for r in model_runs if r.get("config",{}).get("tuning")=="Hindi and Neutral" and r["status"]=="READY"]
    weak={family:max([r for r in valid if r["model"]==family],key=rank,default=None) for family in FAMILIES}
    checkpoints=[r["id"] for r in weak.values() if r]
    if not checkpoints:
        raise RuntimeError("No focused training run succeeded.")
    validation=read_split("Validation")
    truth=validation.label.map(INTERNAL).to_numpy()
    folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(validation,truth,validation.semantic_group_id))
    valcache={}
    testcache={}
    def predict(row,frame,cache):
        weights=row.get("weights") or [1]*len(row["members"])
        ids=[(uid,w) for uid,w in zip(row["members"],weights,strict=True) if w]
        for uid,_ in ids:
            if uid not in cache:
                cache[uid]=Replacement(read(RUNS/(uid+".json"))).predict_proba(frame.text)
        p=ensemble_scores([cache[uid] for uid,_ in ids],[w for _,w in ids],row.get("scale"),row.get("stack"))
        return CLASSES[p.argmax(1)]
    def materialize(anchor, additions, weight):
        keep=[(uid,w) for uid,w in zip(anchor["members"],anchor["weights"],strict=True) if w]
        return dict(name=anchor["name"],members=[uid for uid,w in keep]+additions,
                    weights=[w for _,w in keep]+[weight]*len(additions),scale=anchor.get("scale"))
    with training_slot():
        proposals=[]
        for anchor in anchored:
            for uid in checkpoints:
                for w in (.35,.75,1.25):
                    proposals.append(materialize(anchor,[uid],w))
            proposals.append(materialize(anchor,checkpoints,.35))
        predictions=[predict(r,validation,valcache) for r in proposals]
        def ranking(truth,pred):
            s=measure(truth,pred)
            return s["macro_f1"],s["accuracy"]
        selected=max(range(len(proposals)),key=lambda i:ranking(truth,predictions[i]))
        chosen=proposals[selected]
        val_predictions=predictions[selected]
        cross=np.empty_like(truth)
        for fit,check in folds:
            index=max(range(len(proposals)),key=lambda i:ranking(truth[fit],predictions[i][fit]))
            cross[check]=predictions[index][check]
        expected=measure(truth,cross)
        baseline_val=metrics(validation,predict(anchored[0],validation,valcache))
        chosen_val=metrics(validation,val_predictions)
        passed=(chosen_val["Overall"]["macro_f1"]>baseline_val["Overall"]["macro_f1"]
                and expected["macro_f1"]>=baseline_val["Overall"]["macro_f1"]
                and chosen_val["Hindi"]["macro_f1"]>=baseline_val["Hindi"]["macro_f1"]-.01)
        test=read_split("Internal test")
        outcome=metrics(test,predict(chosen,test,testcache))
        entry=chosen | dict(name="Hindi and Neutral fine-tuned ensemble",uid=UID,
                           kind="grouped-ensemble",eligible_default=passed,grouped_validation=expected,
                           Validation=chosen_val,**{"Internal test":outcome})
        promote={}
        for family,trial in weak.items():
            parent=catalog[family]
            if trial and rank(trial)>rank(read(RUNS/(parent["members"][0]+".json"))):
                candidate=dict(name=family,members=[trial["id"]],config=trial["config"])
                promote[family]=candidate | {"Validation":metrics(validation,predict(candidate,validation,valcache)),
                                 "Internal test":metrics(test,predict(candidate,test,testcache))}
    report["models"]=[promote.get(row["name"],row) for row in report["models"] if row.get("uid")!=UID]+[entry]
    save(RESULT,report)
    summary=[dict(config=p,validation=measure(truth,pred)) for p,pred in zip(proposals,predictions,strict=True)]
    save(OUT,dict(chosen=entry,validation_baseline=baseline_val,validation_neutral_recall=neutral_recall(chosen_val["Overall"]),
                  baseline_validation_neutral_recall=neutral_recall(baseline_val["Overall"]),
                  candidates=summary,focused_runs=[r["id"] for r in valid],promoted_families=list(promote)))
    print("SELECTED",entry["members"],"validation",chosen_val["Overall"],"OOF",expected,
          "internal test",outcome["Overall"],"eligible_default",passed,flush=True)
    print("Promoted standalone families",list(promote),flush=True)
if __name__=="__main__":
    main()
