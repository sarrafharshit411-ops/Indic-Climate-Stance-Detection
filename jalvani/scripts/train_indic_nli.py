"""Train a fresh multilingual NLI encoder on the Indic stance training split."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from transformers import AutoConfig
from train_replacements import train_one

BASE="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
CLAIM="Climate change and global warming is a serious concern."
NAME="mDeBERTa NLI"

def main():
    cfg=AutoConfig.from_pretrained(BASE,local_files_only=True)
    ids={name.lower():int(i) for i,name in cfg.id2label.items()}
    common=dict(base=BASE,initial_label_order=[ids[n] for n in ("entailment","contradiction","neutral")],
                hypothesis=CLAIM,validation_only=True,device="cuda",attention="eager",precision="fp32",
                batch=6,accumulation=3,epochs=4,patience=2,length=160,freeze_lower_layers=6,
                weight_decay=.02,weight_power=.5,warmup=.08,label_smoothing=.03,
                scheduler="cosine",tuning="NLI complement")
    recipes=[("balanced",[42],1.6e-5,2.0),("human",[123],1.2e-5,1.0)]
    success=[]
    for tag,seeds,lr,weight in recipes:
        print("NLI",tag,lr,flush=True)
        success.append(train_one(NAME,f"Indic-verified-{tag}.json",
                                 options=common|dict(seeds=seeds,lr=lr,human_weight=weight)))
    if not any(success):
        raise RuntimeError("No NLI trial completed.")

if __name__=="__main__":
    main()
