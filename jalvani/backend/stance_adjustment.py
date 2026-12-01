"""Shared scoring for validation experiments and the deployed stance classifier."""
import numpy as np
from .core import LABELS

def blend(probabilities, config, specialist=None, languages=None):
    weights = np.asarray(config['weights'],dtype=float)
    if config.get('temperatures'):
        logits = np.log(np.clip(probabilities,1e-8,1))/np.asarray(config['temperatures'])[:,None,None]
        normalized = np.exp(logits-logits.max(2,keepdims=True))
        probabilities = normalized/normalized.sum(2,keepdims=True)
    pooled = np.average(probabilities,axis=0,weights=weights)
    if languages is not None and config.get('language_weights'):
        for language,weights_for_language in config['language_weights'].items():
            mask=np.asarray(languages)==language
            if mask.any():
                pooled[mask]=np.average(np.asarray(probabilities)[:,mask,:],axis=0,weights=weights_for_language)
    if languages is not None and config.get('bengali_expert') is not None:
        bengali=np.asarray(languages)=='Bengali'
        pooled[bengali]=.6*pooled[bengali]+.4*np.asarray(probabilities[config['bengali_expert']])[bengali]
    logits = np.log(np.clip(pooled,1e-8,1))
    logits[:,LABELS.index('DISAGREE')] += config.get('bias',0)
    logits[:,LABELS.index('NEUTRAL')] += config.get('neutral_bias',0)
    if specialist is not None and config.get('specialist_weight',0):
        logits[:,LABELS.index('DISAGREE')] += config['specialist_weight'] * (2*np.asarray(specialist)-1)
    if languages is not None and config.get('bengali_bias',0):
        logits[np.asarray(languages)=='Bengali',LABELS.index('DISAGREE')] += config['bengali_bias']
    adjusted = np.exp(logits-logits.max(1,keepdims=True))
    return adjusted/adjusted.sum(1,keepdims=True)

def language_of(text):
    if any('\u0980'<=c<='\u09ff' for c in text):
        return 'Bengali'
    if any('\u0900'<=c<='\u097f' for c in text):
        return 'Hindi'
    return 'English'

