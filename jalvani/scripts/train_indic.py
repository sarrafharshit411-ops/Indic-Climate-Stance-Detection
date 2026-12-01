"""Select exclusively on validation and evaluate the frozen winner on internal test."""
from itertools import combinations
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import unicodedata

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.indic import ARCHIVE, LABELS, MODEL, REPORT, read_split

def normalize(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

def overlaps(a, b):
    return {k: len(set(a[k].map(normalize)) & set(b[k].map(normalize)))
            for k in ("original_id", "semantic_group_id", "text")}

def evaluate(data, model):
    def score(frame):
        predicted = model.predict(frame.text)
        r = classification_report(frame.label, predicted, labels=LABELS, output_dict=True, zero_division=0)
        return {"macro_f1": r["macro avg"]["f1-score"], "accuracy": r["accuracy"],
                "weighted_f1": r["weighted avg"]["f1-score"],
                "class_f1": {label:r[label]["f1-score"] for label in LABELS},
                "confusion": confusion_matrix(frame.label, predicted, labels=LABELS).tolist()}
    return {"Overall": score(data), **{str(k):score(v) for k,v in data.groupby("language")}}

def main():
    splits = {n:read_split(n) for n in ("Train", "Validation", "Internal test")}
    checks = {f"{a} / {b}":overlaps(splits[a], splits[b]) for a,b in combinations(splits, 2)}
    if any(count for pair in checks.values() for count in pair.values()):
        raise ValueError("Data crosses supplied splits.")
    validation, held = splits["Validation"], splits["Internal test"]
    for name, frame in splits.items():
        if set(zip(frame.label, frame.label_id)) != {("Against","0"),("Favour","1"),("None","2")}:
            raise ValueError(f"Unexpected label mapping in {name}")
        if any(frame[k].str.strip().eq("").any() for k in ("text", "original_id", "semantic_group_id")):
            raise ValueError(f"Blank required field in {name}")
    candidates = []
    best_score = -1
    for subset in ("Human only", "50% synthetic", "Train"):
        data = splits["Train"] if subset == "Train" else read_split(subset)
        if any(any(overlaps(data, split).values()) for split in (validation, held)):
            raise ValueError(f"{subset} overlaps with held-out records.")
        for family in ("Word SVM", "Character SVM", "Word + character SVM", "Word + character logistic"):
            word = TfidfVectorizer(token_pattern=r"(?u)\S+", ngram_range=(1,2), sublinear_tf=True)
            char = TfidfVectorizer(analyzer="char", ngram_range=(2,5), min_df=2, sublinear_tf=True, max_features=90000)
            features = {"Word SVM":word, "Character SVM":char}.get(family)
            if features is None:
                features = FeatureUnion([("word",word), ("char",char)])
            classifier = (LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
                          if family.endswith("logistic") else LinearSVC(class_weight="balanced", random_state=42))
            model = make_pipeline(features, classifier)
            start = time.perf_counter()
            model.fit(data.text, data.label)
            elapsed = time.perf_counter() - start
            metrics = evaluate(validation, model)
            candidate = dict(model=family, training_set=subset, rows=len(data), seconds=elapsed, validation=metrics)
            candidates.append(candidate)
            if metrics["Overall"]["macro_f1"] > best_score:
                winner, best = model, candidate
                best_score = metrics["Overall"]["macro_f1"]
    temp = MODEL.with_suffix(".tmp")
    joblib.dump(winner, temp, compress=3)
    os.replace(temp, MODEL)
    result = dict(archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(), overlaps=checks,
                  splits={k:dict(rows=len(v),sources=v.source.value_counts().to_dict()) for k,v in splits.items()},
                  candidates=candidates, selected=best, internal_test=evaluate(held, winner))
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(best["model"],best["training_set"],best_score)
    print({k:v["macro_f1"] for k,v in result["internal_test"].items()})

if __name__ == "__main__":
    main()
