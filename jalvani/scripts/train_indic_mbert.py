"""Train and evaluate standalone mBERT without reselecting earlier ensembles."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, RUNS, save
from backend.indic import read_split
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics
from train_replacements import train_one

NAME = "mBERT"
TRIALS = [
    ("balanced", dict(lr=4e-5, epochs=4, length=112, weight_decay=.02,
                      warmup=.08, freeze_lower_layers=6, label_smoothing=.04, scheduler="cosine")),
    ("full", dict(lr=3e-5, epochs=3, length=128, weight_decay=.02,
                  warmup=.10, freeze_lower_layers=4, label_smoothing=.03, scheduler="linear")),
]

def main():
    for tag, options in TRIALS:
        dataset = f"Indic-verified-{tag}.json"
        if not (DATA / dataset).is_file():
            raise FileNotFoundError(DATA / dataset)
        print("Training", NAME, tag, flush=True)
        train_one(NAME,dataset,options=dict(seeds=[42],batch=8,accumulation=2,patience=2,
                  device="cuda",validation_only=True,**options))
    runs = [json.loads(path.read_text(encoding="utf-8")) for path in RUNS.glob("*.json")]
    candidates = [r for r in runs if r["model"]==NAME and r.get("dataset","").startswith("Indic-verified-")
                  and r["status"]=="READY"]
    if not candidates:
        raise RuntimeError("No mBERT experiment completed successfully.")
    winner = max(candidates,key=lambda r:r["validation"]["macro avg"]["f1-score"])
    model = Replacement(winner)
    row = dict(name=NAME,members=[winner["id"]],config=winner["config"],dataset=winner["dataset"])
    with training_slot():
        for split in ("Validation","Internal test"):
            frame = read_split(split)
            row[split] = metrics(frame,model.predict(frame.text))
    report = json.loads(RESULT.read_text(encoding="utf-8"))
    report["models"] = [r for r in report["models"] if r["name"]!=NAME] + [row]
    save(RESULT,report)
    print("Selected", winner["id"], winner["dataset"], flush=True)
    for split in ("Validation","Internal test"):
        print(split,row[split],flush=True)

if __name__=="__main__":
    main()
