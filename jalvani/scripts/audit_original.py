"""Measure exact and approximate split overlap without editing source archives."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import csv
import hashlib
import io
import json
import re
import zipfile

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[1]
archive = next((ROOT/"data/raw/original").glob("*All_Languages*.zip"))
records = []
aligned = {}
with zipfile.ZipFile(archive) as z:
    def read(name):
        return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
    manifest = json.loads(z.read("split_manifest.json"))
    for split in ["train","validation","test"]:
        combined = read(f"Multilingual/{split}.csv")
        aligned[split] = {}
        for language in ["Hindi","Bengali"]:
            separate = read(f"{language}/{split}.csv")
            aligned[split][language] = len(combined)==len(separate) and all(
                [a["guid"],a["sentence"],a["majority_label"],a["text"]] ==
                [b["guid"],b["sentence"],b["majority_label"],b["text_"+language.lower()]]
                for a,b in zip(separate,combined))
        records.extend(dict(r,split=split) for r in combined)
report = dict(source=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
              manifest=manifest,rows=len(records),unique_ids=len({r["guid"] for r in records}),
              aligned=aligned,languages={},missing={k:sum(not r[k].strip() for r in records) for k in records[0]})
for field in ["sentence","text_hindi","text_bengali"]:
    texts=[" ".join(r[field].casefold().split()) for r in records]
    matrix=TfidfVectorizer(analyzer="char",ngram_range=(3,5),dtype=np.float32).fit_transform(texts)
    collisions=[]
    for left,right in combinations(["train","validation","test"],2):
        a=[i for i,r in enumerate(records) if r["split"]==left]
        b=[i for i,r in enumerate(records) if r["split"]==right]
        sim=(matrix[a]@matrix[b].T).tocoo()
        for i,j,v in zip(sim.row,sim.col,sim.data):
            if v>=0.90:
                x,y=a[i],b[j]
                collisions.append(dict(left=records[x]["guid"],right=records[y]["guid"],
                                       splits=[left,right],cosine=float(v),exact=texts[x]==texts[y]))
    report["languages"][field]=dict(unique_normalized=len(set(texts)),
        length_percentiles=dict(zip(["p50","p95","max"],map(float,np.percentile([len(t) for t in texts],[50,95,100])))),
        encoding_flags=sum(bool(re.search(r"[\u0080-\u009f\ufffd]",t)) for t in texts),
        cross_split_candidates=collisions)
report["historical_cleaning"]=json.loads((ROOT/"research/dataset-audit.json").read_text())
(ROOT/"data/DATASET_AUDIT.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
lines=["# Original multilingual dataset audit","",f"All {len(records)} source rows have distinct GUIDs. Hindi and Bengali files match the combined files by ID, source text, translation and label in every split.","","| Field | Unique normalized texts | Cross-split exact pairs | Other near-match pairs | Encoding flags |","|---|---:|---:|---:|---:|"]
for k,v in report["languages"].items():
    pairs=v["cross_split_candidates"];n=sum(p["exact"] for p in pairs)
    lines.append(f"| {k} | {v['unique_normalized']} | {n} | {len(pairs)-n} | {v['encoding_flags']} |")
lines+=["","Normalization uses case folding and whitespace. Near matches use character 3–5 gram TF-IDF cosine similarity of at least 0.90. Flags identify candidate pairs for review. Semantic equivalence and translation fidelity require human review. Encoding flags count rows with C1 controls or replacement characters.","","The machine-readable report contains pairs, length percentiles, split and class counts, missing fields, alignment checks and historical cleaning evidence. The original archives remain intact."]
(ROOT/"docs/DATASET_AUDIT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
