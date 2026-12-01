"""Notebook-family replacements with explicit label order and probability averaging."""
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .core import LABELS

BASES={'mDeBERTa NLI':'MoritzLaurer/mDeBERTa-v3-base-mnli-xnli','XLM-R weighted':'FacebookAI/xlm-roberta-base','XLM-R NLI':'symanto/xlm-roberta-base-snli-mnli-anli-xnli','MuRIL weighted':'google/muril-base-cased','IndicBERT v2 weighted':'ai4bharat/IndicBERTv2-MLM-only','mBERT ensemble':'google-bert/bert-base-multilingual-cased','mBERT':'google-bert/bert-base-multilingual-cased'}
class Replacement:
    use_probability_decision=True
    classes_=np.array(LABELS)
    def __init__(self,record):
        self.record=record
    def predict_proba(self,texts):
        texts=list(texts)
        summed=None
        device='cuda' if torch.cuda.is_available() else 'cpu'
        for seed in self.record['config']['seeds']:
            path=Path(self.record['checkpoint'])/str(seed)
            tok=AutoTokenizer.from_pretrained(path)
            model=AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
            parts=[]
            with torch.inference_mode():
                for i in range(0,len(texts),16):
                    chunk=texts[i:i+16]
                    hypothesis=self.record['config'].get('hypothesis')
                    inputs=tok(chunk,text_pair=[hypothesis]*len(chunk) if hypothesis else None,padding=True,truncation=True,max_length=self.record['config']['length'],return_tensors='pt').to(device)
                    parts.append(model(**inputs).logits.float().softmax(-1).cpu().numpy())
            values=np.concatenate(parts)
            summed=values if summed is None else summed+values
            del model
        return summed/len(self.record['config']['seeds'])
    def predict(self,texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]

