import unittest

from finegrained_speech_eval.metrics import compute_metrics


class MetricTests(unittest.TestCase):
    def test_metrics_include_unseen_prediction_label(self):
        result = compute_metrics(["happy", "sad"], ["happy", "neutral"])
        self.assertEqual(result["labels"], ["happy", "neutral", "sad"])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["per_class"]["sad"]["recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
