"""Freeze family winners by validation, then score them on the internal test."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core import RUNS, LABELS, save
from backend.indic import INTERNAL, read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot

ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "research/indic-transformers.json"

def metrics(frame, predictions):
    def score(y, p):
        return dict(macro_f1=f1_score(y,p,labels=LABELS,average="macro",zero_division=0),
                    accuracy=accuracy_score(y,p),
                    weighted_f1=f1_score(y,p,labels=LABELS,average="weighted",zero_division=0),
                    confusion=confusion_matrix(y,p,labels=LABELS).tolist())
    labels = frame.label.map(INTERNAL)
    groups = {"Overall": score(labels,predictions)}
    for language in sorted(frame.language.unique()):
        mask = frame.language.eq(language)
        groups[language] = score(labels[mask],predictions[mask.to_numpy()])
    return groups

def main():
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in RUNS.glob("*.json")]
    ranked = sorted((r for r in runs if r.get("dataset","").startswith("Indic-verified-") and r["status"]=="READY"),
                    key=lambda r:r["validation"]["macro avg"]["f1-score"],reverse=True)
    if not ranked:
        raise RuntimeError("No completed transformer trial.")
    winners = {}
    for row in ranked:
        winners.setdefault(row["model"], row)
    frames = {name:read_split(name) for name in ("Validation","Internal test")}
    saved = {}
    with training_slot():
        for family, record in winners.items():
            model = Replacement(record)
            saved[family] = {key:model.predict_proba(frame.text) for key,frame in frames.items()}
    rows = []
    labels = np.array(LABELS)
    for family, record in winners.items():
        scores = {key:metrics(frame,labels[saved[family][key].argmax(1)]) for key,frame in frames.items()}
        rows.append(dict(name=family, members=[record["id"]], config=record["config"], **scores))
    if len(winners) > 1:
        members = [r["id"] for r in winners.values()]
        arrays = {key:np.array([v[key] for v in saved.values()]) for key in frames}
        scores = {key:metrics(frame, labels[arrays[key].mean(0).argmax(1)]) for key,frame in frames.items()}
        rows.append(dict(name="Equal-weight transformer ensemble", members=members, **scores))
        truth = frames["Validation"].label.map(INTERNAL)
        best = -1
        for weights in product((0,1,2), repeat=len(members)):
            if sum(w > 0 for w in weights) < 2 or all(w%2==0 for w in weights):
                continue
            base = np.average(arrays["Validation"],axis=0,weights=weights)
            for as_bias, neutral_bias in product((-.2,0,.2), repeat=2):
                scale = np.exp([0,as_bias,neutral_bias])
                pred = labels[(base*scale).argmax(1)]
                score = f1_score(truth,pred,labels=LABELS,average="macro",zero_division=0)
                if score>best:
                    best, selected_weights, selected_scale = score,weights,scale
        scores = {key:metrics(frame,labels[(np.average(arrays[key],axis=0,weights=selected_weights)*selected_scale).argmax(1)])
                  for key,frame in frames.items()}
        rows.append(dict(name="Validation-tuned transformer ensemble", members=members,
                         weights=selected_weights, scale=selected_scale.tolist(), **scores))
    save(RESULT,dict(models=rows))
    for row in rows:
        print(row["name"],row["Validation"]["Overall"],row["Internal test"]["Overall"],flush=True)

if __name__=="__main__":
    main()
