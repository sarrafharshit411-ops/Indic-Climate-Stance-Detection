"""Equal-weight ensemble for checkpoints sharing the canonical stance label order."""
import json
import numpy as np
from .core import LABELS, RUNS, joblib
from .stance_adjustment import blend, language_of

ENSEMBLE_NAME = 'XLM-R + MuRIL + IndicBERT v2'
TUNED_ENSEMBLE_NAME = 'GWSD tuned stance ensemble'
class StanceEnsemble:
    classes_ = np.array(LABELS)
    use_probability_decision = True

    def __init__(self, checkpoint):
        data = json.loads(checkpoint.read_text(encoding='utf8'))
        self.members = data['members']
        self.adjustment = data.get('adjustment')
        self.specialist = joblib.load(checkpoint.with_name(data['specialist'])) if data.get('specialist') else None

    def set_language(self, language):
        self.language = language

    def predict_proba(self, texts, languages=None):
        from .inference import load_model
        texts = list(texts)
        if languages is None:
            override = getattr(self,'language',None)
            languages = [override or language_of(text) for text in texts] if self.adjustment else []
        probabilities = []
        for index,uid in enumerate(self.members):
            if self.adjustment and self.adjustment.get('language_weights') and index!=self.adjustment.get('bengali_expert'):
                by_language=self.adjustment['language_weights']
                if all(not by_language.get(lang,self.adjustment['weights'])[index] for lang in set(languages)):
                    probabilities.append(np.zeros((len(texts),len(LABELS))))
                    continue
            if self.adjustment and index==self.adjustment.get('bengali_expert') and 'Bengali' not in languages:
                probabilities.append(np.zeros((len(texts),len(LABELS))))
                continue
            record = json.loads((RUNS/(uid+'.json')).read_text(encoding='utf8'))
            if record['status']!='READY':
                raise ValueError(f'Ensemble member {uid} is unavailable.')
            model = load_model(record)
            if list(model.classes_)!=LABELS:
                raise ValueError('Ensemble member uses an unexpected stance label order.')
            probabilities.append(model.predict_proba(texts))
            del model
        if not self.adjustment:
            return np.mean(np.asarray(probabilities,dtype=np.float64),axis=0)
        positive = None
        if self.specialist:
            positive = self.specialist.predict_proba(texts)[:,list(self.specialist.classes_).index(True)]
        return blend(probabilities,self.adjustment,positive,languages)

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(1)]

