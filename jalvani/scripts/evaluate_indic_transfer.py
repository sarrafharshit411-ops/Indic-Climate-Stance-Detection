"""Score frozen Indic models on a screened GWSD transfer benchmark."""
import json
from pathlib import Path
import sys
import unicodedata

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, LABELS, ROOT, RUNS, save
from backend.indic import INTERNAL, predict_batch
from backend.indic_ensemble import ensemble_scores
from backend.indic_llm import REPORT as LLM_REPORT, predict as qwen
from backend.replacements import Replacement
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import RESULT, metrics

SOURCE = DATA/"GWSD-audited-v1.json"
OUT = ROOT/"research/indic-transfer.json"
THRESHOLD = .90
CLASSES = np.asarray(LABELS)

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def normalize(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())

def screened():
    older=pd.read_json(SOURCE,orient="table")
    ref=pd.read_json(DATA/"Indic-verified-full.json",orient="table")
    candidate=older[(older.split=="test") & older.language.isin(("Hindi","Bengali"))].copy()
    rejected=set()
    for lang, frame in candidate.groupby("language"):
        train=ref[ref.language==lang].text.map(normalize)
        pending=frame.text.map(normalize)
        rejected.update(frame[pending.isin(set(train))].guid)
        vec=TfidfVectorizer(analyzer="char",ngram_range=(3,5),dtype=np.float32)
        xt=vec.fit_transform(train)
        xv=vec.transform(pending)
        pairs=(xv@xt.T).tocoo()
        for index in np.unique(pairs.row[pairs.data>=THRESHOLD]):
            rejected.add(frame.iloc[index].guid)
    kept=candidate[~candidate.guid.isin(rejected)].copy()
    kept["label"]=kept.label.map({v:k for k,v in INTERNAL.items()})
    if any(len(set(group.label))!=3 for _,group in kept.groupby("language")):
        raise ValueError("Transfer split needs all labels per language.")
    return kept,dict(source=SOURCE.name,threshold=THRESHOLD,initial_rows=len(candidate),
                     excluded_source_groups=len(rejected),rows=len(kept),sources=kept.guid.nunique(),
                     by_language=kept.language.value_counts().to_dict(),
                     caveat="Lexical screening cannot establish semantic independence or eliminate annotation differences.")

def main():
    frame,audit=screened()
    current=read(RESULT)["models"]
    change=ROOT/"research/indic-generalization-tuning.json"
    previous=read(change)["previous"] if change.is_file() else {}
    memo={}
    def augmented(row):
        member_ids=row["members"]
        weights=row.get("weights") or [1]*len(member_ids)
        parts=[]
        used=[]
        for uid,w in zip(member_ids,weights,strict=True):
            if w:
                if uid not in memo:
                    memo[uid]=Replacement(read(RUNS/(uid+".json"))).predict_proba(frame.text)
                parts.append(memo[uid])
                used.append(w)
        p=ensemble_scores(parts,used,row.get("scale",row.get("decision_scale")),row.get("stack"))
        return metrics(frame,CLASSES[p.argmax(1)])
    data={}
    with training_slot():
        for row in current:
            name=row["name"]
            scores=augmented(row)
            item=dict(members=row["members"],test=scores)
            old=previous.get(name)
            if old and old["members"]!=row["members"]:
                item["previous"]=augmented(old)
            data[name]=item
            print(name,scores["Overall"],flush=True)
        data["Character SVM"]=dict(members=["character-svm"],test=metrics(frame,np.asarray(predict_batch(frame.text))))
        llm=read(LLM_REPORT)
        scores=metrics(frame,np.asarray(qwen(llm["adapter"],frame.text.tolist(),llm["config"]["length"])))
        item=dict(members=[llm["id"]],test=scores)
        past=LLM_REPORT.with_name("indic-llm-before-refine.json")
        if past.is_file():
            old=read(past)
            item["previous"]=metrics(frame,np.asarray(qwen(old["adapter"],frame.text.tolist(),old["config"]["length"])))
        data[llm["name"]]=item
    save(OUT,dict(audit=audit,models=data))
    print(audit,flush=True)

if __name__=="__main__":
    import argparse
    options=argparse.ArgumentParser()
    options.add_argument("--select-pools",action="store_true")
    if options.parse_args().select_pools:
        from scripts.select_indic_checkpoint_pools import main as select_pools
        select_pools()
    main()
