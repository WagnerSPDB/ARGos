import unittest
from core.classifier import validate_checkpoint, is_positive, THRESHOLD

def fixture():
    return {"architecture":"vit_b16", "stage":"final_full_development_refit",
            "run_tag":"principal_final_refit_v1", "epoch":10, "input_size":224,
            "clahe":True, "clahe_clip":2.0, "clahe_grid":(8,8),
            "hyperparameters":{"learning_rate":.0001,"effective_batch":32,
                               "weight_decay":.0001,"optimizer":"AdamW"},
            "mean":[.4,.3,.2], "std":[.2,.2,.2], "model_state_dict":{}}

class TestClassifier(unittest.TestCase):
    def test_decision(self):
        self.assertTrue(is_positive(THRESHOLD))
        self.assertFalse(is_positive(THRESHOLD-1e-8))
        self.assertTrue(is_positive(.5))
    def test_invalid(self):
        for score in [float("nan"),-1,1.1]:
            with self.assertRaises(ValueError):
                is_positive(score)
    def test_metadata(self):
        mean, std = validate_checkpoint(fixture())
        self.assertEqual(mean,(.4,.3,.2))
        self.assertEqual(std,(.2,.2,.2))
    def test_other_checkpoint(self):
        c=fixture()
        c["epoch"]=30
        with self.assertRaises(ValueError):
            validate_checkpoint(c)
    def test_bad_normalization(self):
        c=fixture()
        c["std"]=[0,.2,.2]
        with self.assertRaises(ValueError):
            validate_checkpoint(c)
