"""Train a CPU deployment model with both archives' held-out sources protected."""
import csv
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
LANGS = ["sentence", "text_hindi", "text_bengali"]
LABELS = ["agrees", "disagrees", "neutral"]


def rows(z, path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode("utf-8-sig"))))


def norm(text):
    return " ".join(text.casefold().split())


def main():
    raw = ROOT / "data/raw/original"
    with zipfile.ZipFile(next(raw.glob("*All_Languages*.zip"))) as z:
        splits = {s: rows(z, f"Multilingual/{s}.csv") for s in ["train","validation","test"]}
    blocked = splits["test"] + splits["validation"]
    with zipfile.ZipFile(next(raw.glob("*train_validation*.zip"))) as z:
        blocked += rows(z, "test.csv") + rows(z, "validation.csv")
    ids = {r["guid"] for r in blocked}
    texts = {norm(r[k]) for r in blocked for k in LANGS if k in r}
    train = [r for r in splits["train"] if r["guid"] not in ids and all(norm(r[k]) not in texts for k in LANGS)]
    def expand(records):
        return ([r[k] for r in records for k in LANGS],
                [r["majority_label"] for r in records for k in LANGS])
    x, y = expand(train)
    vx, vy = expand(splits["validation"])
    out = ROOT / "models/production"
    best = -1
    trials = []
    for name in ["word-logistic","word-svm","word-char-svm"]:
        word = TfidfVectorizer(ngram_range=(1,2),token_pattern=r"(?u)\S+",sublinear_tf=True)
        features = FeatureUnion([("word", word), ("char", TfidfVectorizer(analyzer="char",ngram_range=(3,5),max_features=50000))]) if name=="word-char-svm" else word
        clf = LogisticRegression(max_iter=500,class_weight="balanced",random_state=42) if name=="word-logistic" else LinearSVC(class_weight="balanced",random_state=42)
        model = Pipeline([("features",features),("classifier",clf)])
        start=time.perf_counter()
        model.fit(x,y)
        duration=time.perf_counter()-start
        start=time.perf_counter()
        predicted=model.predict(vx)
        report=classification_report(vy,predicted,labels=LABELS,output_dict=True,zero_division=0)
        trials.append(dict(name=name,training_seconds=duration,inference_seconds=time.perf_counter()-start,
                           validation=report, confusion=confusion_matrix(vy,predicted,labels=LABELS).tolist(),
                           languages={k:classification_report(vy[i::3],predicted[i::3],labels=LABELS,output_dict=True,zero_division=0) for i,k in enumerate(LANGS)}))
        score=report["macro avg"]["f1-score"]
        if score>best:
            best=score
            winner=name
            joblib.dump(model,out/"portable.joblib",compress=3)
    artifact=out/"portable.joblib"
    joblib.load(artifact).predict(vx[:3])
    meta=dict(winner=winner,training_sources=len(train),validation_sources=len(splits["validation"]),
              sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),size=artifact.stat().st_size,trials=trials)
    (out/"portable.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    print(winner,best,len(train),artifact.stat().st_size)


if __name__=="__main__":
    main()
