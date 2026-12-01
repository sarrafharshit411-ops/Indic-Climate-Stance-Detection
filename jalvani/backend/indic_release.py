"""Indic model catalog, validation selection and inference shared by API and CLI."""
from functools import lru_cache
import json
from pathlib import Path
import threading

import numpy as np

from .core import LABELS, RUNS, ROOT
from .indic import REPORT, predict_batch
from .indic_ensemble import ensemble_scores
from .indic_llm import MODEL_NAME, REPORT as LLM_REPORT

RESULT = ROOT / "research/indic-transformers.json"
TRANSFER = ROOT / "research/indic-transfer.json"
RETRAIN = ROOT / "research/examiner-gwsd-retrain.json"
CLASSIC = "character-svm"
LLM = "qwen-lora"
FAMILIES = ["MuRIL weighted", "IndicBERT v2 weighted", "XLM-R weighted", "mBERT", "mDeBERTa NLI", "XLM-R NLI"]
prediction_lock = threading.Lock()

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def summarize(record):
    group = {"Overall": record, **record.get("language_reports",{})}
    return {k:dict(macro_f1=v["macro avg"]["f1-score"],accuracy=v["accuracy"],
                   weighted_f1=v["weighted avg"]["f1-score"],confusion=v.get("confusion"))
            for k,v in group.items()}

def results():
    original = read_json(REPORT)
    rows = [dict(name=original["selected"]["model"], id=CLASSIC, status="READY",
                 validation=original["selected"]["validation"], test=original["internal_test"],
                 config={"Training mix": "All 2,700 rows"}, label_order=["Against","Favour","None"])]
    final = {r["name"]:r for r in read_json(RESULT)["models"]} if RESULT.exists() else {}
    records = []
    for path in RUNS.glob("*.json"):
        r = read_json(path)
        if r.get("dataset","").startswith("Indic-verified-"):
            records.append(r)
    for name in FAMILIES:
        trials = sorted([r for r in records if r["model"]==name],key=lambda r:r["start"],reverse=True)
        ready = sorted((r for r in trials if r["status"]=="READY"),
                       key=lambda r:r["validation"]["macro avg"]["f1-score"],reverse=True)
        info = final.get(name)
        row = dict(name=name, label_order=["Favour","Against","None"], status=trials[0]["status"] if trials else "QUEUED",
                   active=trials[0].get("progress") if trials else None,
                   trials=[dict(id=r["id"],status=r["status"],dataset=r["dataset"],epochs=r.get("epochs",[]),
                                config=r["config"],seconds=r.get("seconds")) for r in trials])
        if ready:
            row.update(id=ready[0]["id"],validation=summarize(ready[0]["validation"]),
                       config=ready[0]["config"])
        if info and info["members"] == [row.get("id")]:
            row["test"] = info["Internal test"]
            if info.get("decision_scale"):
                row["validation"] = info["Validation"]
                row["decision_scale"] = info["decision_scale"]
        rows.append(row)
    for uid, name in [("ensemble","Equal-weight transformer ensemble"),
                      ("tuned-ensemble","Validation-tuned transformer ensemble")]:
        ensemble = final.get(name)
        if ensemble:
            rows.append(dict(id=uid,name=name,status="READY",label_order=["Favour","Against","None"],
                             validation=ensemble["Validation"],test=ensemble["Internal test"]))
    for entry in final.values():
        if entry.get("kind") in ("checkpoint-pool","grouped-ensemble"):
            rows.append(dict(id=entry["uid"],name=entry["name"],status="READY",
                             pool=entry["members"],label_order=["Favour","Against","None"],
                             weights=entry.get("weights"),decision_scale=entry.get("scale"),stack=entry.get("stack"),
                             eligible_default=entry.get("eligible_default",True),
                             grouped_validation=entry.get("grouped_validation"),
                             validation=entry["Validation"],test=entry["Internal test"]))
    if LLM_REPORT.is_file():
        llm = read_json(LLM_REPORT)
        row = dict(name=MODEL_NAME, status=llm["status"], family="Instruction-tuned LLM",
                   label_order=["Favour", "Against", "None"], active=llm.get("active"),
                   base_validation=llm.get("base_validation"), selected_epoch=llm.get("selected_epoch"),
                   trials=[])
        history=[llm]
        for filename in ("indic-llm-before-refine.json","indic-llm-refine.json"):
            candidate=LLM_REPORT.with_name(filename)
            if candidate.is_file():
                attempt=read_json(candidate)
                if attempt["id"] not in {r["id"] for r in history}:
                    history.append(attempt)
        for attempt in history:
            tag = "human" if attempt["config"].get("training_mix")=="Human only" else "balanced"
            row["trials"].append(dict(id=attempt["id"],status=attempt["status"],
                dataset=f"Indic-verified-{tag}.json",epochs=attempt["epochs"],config=attempt["config"],
                seconds=attempt.get("seconds")))
        if llm["status"] == "READY" and Path(llm["adapter"],"adapter_model.safetensors").is_file():
            row.update(id=LLM, validation=llm["validation"], test=llm["test"])
        rows.append(row)
    transfer = read_json(TRANSFER) if TRANSFER.is_file() else None
    for row in rows:
        sample = transfer["models"].get(row["name"]) if transfer else None
        if not sample or not row.get("id"):
            continue
        if row["id"] == LLM:
            ids = [llm["id"]]
        elif row["id"] in ("ensemble","tuned-ensemble"):
            ids = final[row["name"]]["members"]
        else:
            ids = row.get("pool",[row["id"]])
        if ids == sample["members"]:
            row["transfer"] = sample["test"]
    best = max((r for r in rows if r.get("id") and r.get("eligible_default",True)),key=lambda r:r["validation"]["Overall"]["macro_f1"])
    retrained = read_json(RETRAIN) if RETRAIN.is_file() else None
    comparison = (dict(models=retrained["selection"]["selected"]["models"],test=retrained["test"],
                       rows=retrained["rows_used"]) if retrained else None)
    return dict(models=rows,best=best["id"],splits=original["splits"],overlaps=original["overlaps"],baselines=original["candidates"],transfer_audit=transfer["audit"] if transfer else None,examiner_retrain=comparison)

def choose(model_id):
    report = results()
    model_id = report["best"] if model_id == "best" else model_id
    if model_id == "mbert":
        model_id = next((row.get("id") for row in report["models"] if row["name"] == "mBERT"), None)
    if model_id is None:
        raise ValueError("mBERT is not available yet.")

    if model_id not in {r.get("id") for r in report["models"]}:
        raise ValueError("Choose an available model.")
    if model_id == CLASSIC:
        return predict_batch
    if model_id == LLM:
        llm = read_json(LLM_REPORT)
        if llm["status"] == "READY":
            from .indic_llm import predict
            def classify(texts, progress=None):
                with prediction_lock:
                    return predict(llm["adapter"],texts,llm["config"]["length"],progress)
            return classify
    if model_id in ("ensemble","tuned-ensemble"):
        prefix = "Equal-weight" if model_id == "ensemble" else "Validation-tuned"
        ensemble = next(r for r in read_json(RESULT)["models"] if r["name"].startswith(prefix))
        return lambda texts, progress=None: transformer_labels(
            ensemble["members"],texts,ensemble.get("weights"),ensemble.get("scale"))
    selected = next(r for r in report["models"] if r.get("id") == model_id)
    scale = selected.get("decision_scale")
    return lambda texts, progress=None: transformer_labels(
        selected.get("pool",[model_id]),texts,weights=selected.get("weights"),
        scale=scale,stack=selected.get("stack"))

@lru_cache(maxsize=1)
def load_encoder(uid):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    r = read_json(RUNS/(uid+".json"))
    local = Path(r["checkpoint"])/str(r["config"]["seeds"][0])
    tokenizer = AutoTokenizer.from_pretrained(local,local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(local,local_files_only=True).eval()
    return tokenizer, model, r["config"]

def transformer_labels(ids,texts,weights=None,scale=None,stack=None):
    import torch
    parts=[]
    active=[]
    with prediction_lock, torch.inference_mode():
        for uid, weight in zip(ids,weights or [1]*len(ids),strict=True):
            if weight == 0:
                continue
            if len(ids)>1:
                load_encoder.cache_clear()
            tokenizer, model, config = load_encoder(uid)
            hypothesis = config.get("hypothesis")
            values=[]
            for start in range(0,len(texts),16):
                chunk=texts[start:start+16]
                batch = tokenizer(chunk,text_pair=[hypothesis]*len(chunk) if hypothesis else None,
                                  padding=True,truncation=True,max_length=config["length"],return_tensors="pt")
                values.append(model(**batch).logits.float().softmax(-1).numpy())
            del model
            parts.append(np.concatenate(values))
            active.append(weight)
    scores=ensemble_scores(parts,active,scale,stack)
    return np.array(LABELS)[scores.argmax(1)].tolist()
