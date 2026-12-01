import io
from pathlib import Path
import zipfile
from functools import lru_cache
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/original/Indic_Climate_Stance_Dataset_Final_Verified.zip"
MODEL = ROOT / "models/production/indic-stance.joblib"
REPORT = MODEL.with_suffix(".json")
LABELS = ("Against", "Favour", "None")
INTERNAL = dict(zip(LABELS, ("DISAGREE", "AGREE", "NEUTRAL")))
MEMBERS = {"Train": "train_split", "Validation": "validation_split", "Internal test": "test_split",
           "Human only": "train_human_only", "50% synthetic": "train_reduced_synthetic_50_50"}

def read_split(name):
    with zipfile.ZipFile(ARCHIVE) as archive:
        payload = archive.read(MEMBERS[name] + ".csv")
    return pd.read_csv(io.BytesIO(payload), encoding="utf-8-sig", dtype=str, keep_default_na=False)

@lru_cache(maxsize=1)
def load_model(modified):
    return joblib.load(MODEL)

def predict_batch(texts, progress=None):
    model = load_model(MODEL.stat().st_mtime_ns)
    result = [INTERNAL[label] for label in model.predict(texts)]
    if progress:
        progress(1.0)
    return result
