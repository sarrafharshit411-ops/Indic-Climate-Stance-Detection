"""Fine-tune Qwen with LoRA, select by validation, and evaluate the saved adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import uuid

import numpy as np
import torch
from transformers import AutoModelForCausalLM, get_cosine_schedule_with_warmup, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.core import DATA, LABELS, ROOT, dataset, save
from backend.indic import ARCHIVE, INTERNAL, read_split
from backend.indic_llm import BASE, MODEL_NAME, REPORT, configure_peft, encode, scores, tokenizer
from backend.worker_lock import training_slot
from scripts.evaluate_indic_transformers import metrics
from scripts.train_indic import overlaps
from scripts.retune_indic_mbert import FULL, TRAIN_CACHE

def evaluate(model, tok, encoded, frame):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat([scores(model, tok, encoded[i:i + 12]).cpu()
                            for i in range(0, len(encoded), 12)])
    return metrics(frame, np.array(LABELS)[logits.argmax(-1).numpy()])

def train(refine=False):
    configure_peft()
    from peft import LoraConfig, PeftModel, get_peft_model
    uid = uuid.uuid4().hex
    adapter = ROOT / "models" / uid
    settings = dict(base=BASE, length=128, lr=1.5e-4, epochs=4, batch=8, accumulation=2,
                    seed=42, rank=16, training_mix="50% synthetic", schedule="cosine", warmup=.08)
    previous = json.loads(REPORT.read_text(encoding="utf-8")) if refine else None
    record_path = REPORT.with_name("indic-llm-refine.json") if refine else REPORT
    if previous:
        if previous["status"] != "READY":
            raise ValueError("Refinement requires a ready Qwen adapter.")
        settings.update(length=224,lr=4e-5,epochs=3,batch=6,accumulation=3,
                        training_mix="Human only",teacher_weight=.45,temperature=1.6,parent_run=previous["id"])
    report = dict(id=uid, name=MODEL_NAME, status="TRAINING", config=settings, epochs=[],
                  archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())
    save(record_path, report)
    start = time.time()
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this laptop training run.")
        set_seed(settings["seed"])
        train_rows, val, held = (read_split(n) for n in (settings["training_mix"], "Validation", "Internal test"))
        for other in (val, held):
            if any(overlaps(train_rows, other).values()):
                raise ValueError("Training and evaluation rows overlap.")
        tok = tokenizer()
        x = encode(tok, train_rows.text, settings["length"])
        v = encode(tok, val.text, settings["length"])
        labels = torch.tensor([LABELS.index(INTERNAL[label]) for label in train_rows.label], device="cuda")
        base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, local_files_only=True).to("cuda")
        teacher = None
        if previous:
            model = PeftModel.from_pretrained(base,previous["adapter"],is_trainable=True)
            report["base_validation"] = previous["base_validation"]
            full = dataset(FULL).query("split == 'train'")
            keys = ["original_id","language","text"]
            from pandas import MultiIndex
            position = MultiIndex.from_frame(full[keys]).get_indexer(MultiIndex.from_frame(train_rows[keys]))
            if (position < 0).any():
                raise ValueError("Some Qwen training examples have no teacher scores.")
            with np.load(ROOT/TRAIN_CACHE,allow_pickle=False) as cache:
                if cache["dataset_sha256"].item()!=hashlib.sha256((DATA/FULL).read_bytes()).hexdigest():
                    raise ValueError("Teacher predictions do not match the training dataset.")
                teacher = torch.tensor(cache["scores"][position],device="cuda",dtype=torch.float32)
        else:
            report["base_validation"] = evaluate(base,tok,v,val)
            print("Base validation macro-F1", report["base_validation"]["Overall"]["macro_f1"], flush=True)
            model = get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,
                target_modules=["q_proj","k_proj","v_proj","o_proj"],task_type="CAUSAL_LM"))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params,lr=settings["lr"],weight_decay=.01)
        steps = settings["epochs"] * int(np.ceil(len(x) / (settings["batch"] * settings["accumulation"])))
        sched = get_cosine_schedule_with_warmup(opt, int(settings["warmup"]*steps), steps)
        rng = np.random.default_rng(settings["seed"])
        best = -1
        for epoch in range(1, settings["epochs"] + 1):
            model.train()
            batches = np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / settings["batch"])))
            for step, ids in enumerate(batches, 1):
                logits = scores(model,tok,[x[i] for i in ids])
                loss = torch.nn.functional.cross_entropy(logits,labels[ids],label_smoothing=.03)
                if teacher is not None:
                    temp = settings["temperature"]
                    distill = torch.nn.functional.kl_div((logits/temp).log_softmax(-1),
                                (teacher[ids]/temp).softmax(-1),reduction="batchmean")*temp**2
                    loss = (1-settings["teacher_weight"])*loss + settings["teacher_weight"]*distill
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss.")
                window = min(settings["accumulation"],len(batches)-((step-1)//settings["accumulation"])*settings["accumulation"])
                (loss/window).backward()
                if step % settings["accumulation"] == 0 or step == len(batches):
                    torch.nn.utils.clip_grad_norm_(params,1)
                    opt.step()
                    sched.step()
                    opt.zero_grad()
                if step % 25 == 0:
                    report["active"] = dict(epoch=epoch,batch=step,batches=len(batches))
                    save(record_path,report)
            validation = evaluate(model,tok,v,val)
            value = validation["Overall"]["macro_f1"]
            report["epochs"].append(dict(epoch=epoch,validation_macro_f1=value))
            if value > best:
                best = value
                report["selected_epoch"] = epoch
                report["validation"] = validation
                model.save_pretrained(adapter)
                tok.save_pretrained(adapter)
            save(record_path,report)
            print("Epoch", epoch, value, flush=True)
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        set_peft_model_state_dict(model,load_file(str(adapter/"adapter_model.safetensors")))
        restored = evaluate(model,tok,v,val)
        if abs(restored["Overall"]["macro_f1"] - best) > 1e-9:
            raise RuntimeError("Reloaded validation score differs from the selected checkpoint.")
        report.update(status="READY",adapter=str(adapter),seconds=time.time()-start)
        report["promoted"] = previous is None or best > previous["validation"]["Overall"]["macro_f1"]
        if report["promoted"]:
            report["test"] = evaluate(model,tok,encode(tok,held.text,settings["length"]),held)
            print("Internal test macro-F1", report["test"]["Overall"]["macro_f1"],flush=True)
            if previous:
                save(REPORT.with_name("indic-llm-before-refine.json"),previous)
                save(REPORT,report)
        else:
            print("Validation improved insufficiently; original Qwen retained",flush=True)
    except Exception:
        report.update(status="FAILED",error=traceback.format_exc())
        raise
    finally:
        save(record_path,report)

if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--refine",action="store_true")
    with training_slot():
        train(cli.parse_args().refine)
