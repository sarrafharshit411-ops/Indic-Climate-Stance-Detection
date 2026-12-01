"""One resident checkpoint per runtime; serialize model operations on the laptop."""
import gc,threading,time
from pathlib import Path
import numpy as np
from .core import LABELS
from .registry import resolve
from .inference import load_model,predict_one

class ResidentEncoder:
    classes_=np.array(LABELS)
    use_probability_decision=True
    def __init__(self,r):
        import torch
        from transformers import AutoTokenizer,AutoModelForSequenceClassification
        self.max_length=r['config']['length']
        self.hypothesis=r['config'].get('hypothesis')
        path=Path(r['checkpoint'])/str(r['config']['seeds'][0])
        self.tok=AutoTokenizer.from_pretrained(path)
        self.model=AutoModelForSequenceClassification.from_pretrained(path).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    def predict_proba(self,texts):
        import torch
        with torch.inference_mode():
            texts=list(texts)
            batch=self.tok(texts,text_pair=[self.hypothesis]*len(texts) if self.hypothesis else None,padding=True,truncation=True,max_length=self.max_length,return_tensors='pt').to(self.model.device)
            return self.model(**batch).logits.float().softmax(-1).cpu().numpy()
    def predict(self,texts):return self.classes_[self.predict_proba(texts).argmax(1)]

class Runtime:
    def __init__(self):
        self.uid=None
        self.model=None
        self.lock=threading.RLock()
    def unload(self):
        with self.lock:
            self.model=None;self.uid=None
            gc.collect()
            import sys
            if 'torch' in sys.modules:sys.modules['torch'].cuda.empty_cache()
    def load(self,uid):
        with self.lock:
            if self.uid==uid:return self.model
            r=resolve(uid)
            if r['status']!='READY':raise ValueError('Checkpoint is unavailable.')
            self.unload()
            from .llmlab import lab
            if lab.model is not None:lab.unload()
            self.model=ResidentEncoder(r) if r.get('family')=='notebook-replacement' and len(r['config']['seeds'])==1 else load_model(r)
            self.uid=uid
            return self.model
    def classify_many(self, uid, texts, progress=None):
        from .ensemble import StanceEnsemble
        from .stance_adjustment import language_of
        with self.lock:
            model = self.load(uid)
            if isinstance(model, StanceEnsemble):
                probabilities = model.predict_proba(texts, languages=[language_of(text) for text in texts])
                labels = model.classes_[probabilities.argmax(axis=1)].tolist()
                if progress:
                    progress(1.0)
                return labels
            labels = []
            for i, text in enumerate(texts, 1):
                labels.append(self.analyze(uid, text, "Auto")["stance"])
                if progress:
                    progress(i / len(texts))
            return labels

    def analyze(self,uid,text,lang,explain=False):
        if not text.strip():raise ValueError('Enter nonempty text.')
        if lang.startswith('Auto'):
            lang='Bengali' if any('\u0980'<=ch<='\u09ff' for ch in text) else 'Hindi' if any('\u0900'<=ch<='\u097f' for ch in text) else 'English'
        with self.lock:
            model=self.load(uid)
            if hasattr(model,'set_language'):model.set_language(lang)
            elif hasattr(model,'tokenizer'):model.language=lang
            start=time.perf_counter()
            stance,probs=predict_one(model,text)
            ms=(time.perf_counter()-start)*1000
            signals=[]
            method=None
            if explain and isinstance(model,ResidentEncoder):
                method='Change in predicted-class probability when one word is removed'
                words=text.split()
                index=LABELS.index(stance)
                if len(words)>1:
                    variants=[' '.join(words[:i]+words[i+1:]) for i in range(min(len(words),24))]
                    changes=[]
                    for j in range(0,len(variants),4):changes.extend(probs[stance]-model.predict_proba(variants[j:j+4])[:,index])
                    signals=sorted([dict(feature=w,change=float(v)) for w,v in zip(words,changes)],key=lambda x:-abs(x['change']))[:8]
            elif explain and hasattr(model,'named_steps'):
                features=model.named_steps['features'];clf=model.named_steps['classifier']
                row=features.transform([text]).tocsr()
                if hasattr(clf,'coef_') or hasattr(clf,'feature_log_prob_'):
                    weights=clf.coef_ if hasattr(clf,'coef_') else clf.feature_log_prob_
                    values=row.multiply(weights[list(clf.classes_).index(stance)]).tocsr()
                    method='Feature contributions to the predicted class score'
                    pairs=zip(features.get_feature_names_out()[values.indices],values.data)
                elif hasattr(clf,'feature_importances_'):
                    method='Global tree importance for features present in this text'
                    pairs=zip(features.get_feature_names_out()[row.indices],clf.feature_importances_[row.indices])
                else:pairs=[]
                signals=sorted([dict(feature=n,change=float(v)) for n,v in pairs],key=lambda x:-abs(x['change']))[:8]
            return dict(model=resolve(uid)['model'],id=uid,stance=stance,language=lang,probabilities=probs,confidence=probs[stance] if probs else None,milliseconds=ms,signals=signals,signal_method=method)
runtime=Runtime()

