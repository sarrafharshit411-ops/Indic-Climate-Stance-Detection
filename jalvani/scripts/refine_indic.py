"""Validation-only domain adaptation from the best balanced trials."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import RUNS
from scripts.tune_indic import create_data
from train_replacements import train_one

def main():
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in RUNS.glob("*.json")]
    best = sorted((r for r in runs if r.get("dataset")=="Indic-verified-balanced.json" and r["status"]=="READY"),
                  key=lambda r:r["validation"]["macro avg"]["f1-score"],reverse=True)
    for name, subset, lr in [("adapt", "Human only", 1.5e-5), ("full", "Train", 1.2e-5)]:
        dataset = create_data(name,subset)
        for r in best[:2]:
            parent = Path(r["checkpoint"])/str(r["config"]["seeds"][0])
            print("REFINE",name,r["model"],r["id"],flush=True)
            train_one(r["model"],dataset,options=dict(base=str(parent),parent_run=r["id"],lr=lr,
                batch=8,accumulation=2,epochs=3,length=128,freeze_lower_layers=6,weight_power=.5,
                label_smoothing=.03,weight_decay=.02,patience=2,device="cuda",validation_only=True))

if __name__=="__main__":
    main()
