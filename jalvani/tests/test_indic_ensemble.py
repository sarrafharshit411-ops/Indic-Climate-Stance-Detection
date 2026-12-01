import unittest
import numpy as np
from backend.indic_ensemble import ensemble_scores, features

class EnsembleScoreTests(unittest.TestCase):
    def setUp(self):
        self.probs=np.array([[[.6,.2,.2],[.1,.7,.2]],[[.4,.5,.1],[.5,.2,.3]]])

    def test_weighted_scores_and_scale(self):
        expected=(2*self.probs[0]+self.probs[1])/3
        np.testing.assert_allclose(ensemble_scores(self.probs,[2,1],[1,2,1]),expected*[1,2,1])

    def test_stacking_retains_model_and_class_order(self):
        x=features(self.probs)
        np.testing.assert_allclose(x.reshape(2,2,3).mean(axis=2),0,atol=1e-12)
        stack={"coef":np.concatenate((np.eye(3),np.zeros((3,3))),axis=1).tolist(),
               "intercept":[0,0,0]}
        np.testing.assert_array_equal(ensemble_scores(self.probs,stack=stack).argmax(1),[0,1])
