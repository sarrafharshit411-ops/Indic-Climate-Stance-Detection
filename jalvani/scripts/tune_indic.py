"""Validation-only transformer trials for the supplied Indic archive."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.indic import ARCHIVE, INTERNAL, read_split
from backend.core import DATA, RUNS, pd, save
from backend.quality import near_pairs
from train_replacements import train_one

FAMILIES = ("MuRIL weighted", "IndicBERT v2 weighted", "XLM-R weighted")
PREFIX = "Indic-verified-"
TRIALS = [
    ("balanced", "50% synthetic", dict(lr=4e-5, epochs=4, length=112, weight_decay=.02,
                                      warmup=.08, freeze_lower_layers=6, label_smoothing=.04, scheduler="cosine")),
    ("human", "Human only", dict(lr=3e-5, epochs=5, length=128, weight_decay=.03,
                                 warmup=.12, freeze_lower_layers=4, weight_power=.5, scheduler="linear")),
]

def create_data(tag, subset):
    frames = []
    for split, source in [("train",subset), ("validation","Validation"), ("test","Internal test")]:
        frame = read_split(source).rename(columns={"semantic_group_id":"guid"})
        frame["label"] = frame.label.map(INTERNAL)
        frames.append(frame.assign(split=split))
    data = pd.concat(frames, ignore_index=True)
    # Preserve both evaluation files. Remove only training groups flagged as near matches.
    blocked = set()
    for pair in near_pairs(data):
        left, right = pair["left_split"], pair["right_split"]
        if (left == "train") != (right == "train"):
            blocked.add(pair["left"] if left == "train" else pair["right"])
    clean = data[~((data.split=="train") & data.guid.isin(blocked))]
    path = DATA/f"{PREFIX}{tag}.json"
    clean.to_json(path, orient="table", force_ascii=False)
    save(DATA.parent/"research"/f"{PREFIX}{tag}-audit.json",dict(rows=clean.split.value_counts().to_dict(),
         excluded_training_groups=sorted(blocked),archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()))
    return path.name

def main():
    for tag, subset, options in TRIALS:
        name = create_data(tag,subset)
        for family in FAMILIES:
            print("BEGIN", family, tag, flush=True)
            train_one(family,name,options=dict(batch=8,accumulation=2,patience=2,
                      device="cuda",validation_only=True, **options))

if __name__=="__main__":
    main()
