"""Train a second fresh NLI architecture with a bilingual consistency loss."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoConfig
from backend.replacements import BASES
from scripts.train_indic_nli import CLAIM
from train_replacements import train_one

NAME="XLM-R NLI"

def main():
    source=BASES[NAME]
    snapshot=Path(HF_HUB_CACHE)/("models--"+source.replace("/","--"))/"snapshots"/"d3e3fd247745cb7f47d411b824f14acb9431efc1"
    base=str(snapshot) if (snapshot/"config.json").is_file() else source
    cfg=AutoConfig.from_pretrained(base,local_files_only=True)
    order={str(v).lower():int(k) for k,v in cfg.id2label.items()}
    print("NLI label mapping",order,flush=True)
    if set(order)!={"entailment","contradiction","neutral"}:
        raise ValueError("Unrecognized pretrained NLI label mapping.")
    options=dict(base=base,source_checkpoint=source,seeds=[171],lr=1.5e-5,length=160,epochs=4,patience=2,batch=8,accumulation=2,
                 hypothesis=CLAIM,initial_label_order=[order[k] for k in ("entailment","contradiction","neutral")],
                 freeze_lower_layers=6,bilingual_pairs=True,consistency=.18,human_weight=2.0,
                 validation_only=True,device="cuda",weight_decay=.02,label_smoothing=.02,
                 scheduler="cosine",warmup=.08,tuning="NLI bilingual consistency")
    if not train_one(NAME,"Indic-verified-balanced.json",options=options):
        raise RuntimeError("XLM-R NLI training failed.")
if __name__=="__main__":
    main()
