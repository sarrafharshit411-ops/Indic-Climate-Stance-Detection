"""Probability combinations shared by evaluation and serving."""
import numpy as np


def features(probabilities):
    log_scores = np.log(np.clip(np.asarray(probabilities), 1e-7, 1))
    centered = log_scores - log_scores.mean(axis=2, keepdims=True)
    return np.concatenate(centered, axis=1)


def ensemble_scores(probabilities, weights=None, scale=None, stack=None):
    if stack is not None:
        return features(probabilities) @ np.asarray(stack["coef"]).T + np.asarray(stack["intercept"])
    mixed = np.average(probabilities, axis=0, weights=weights)
    return mixed if scale is None else mixed * np.asarray(scale)
