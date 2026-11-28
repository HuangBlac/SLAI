import unittest

from finegrained_speech_eval.metrics import compute_metrics


class MetricTests(unittest.TestCase):
    def test_metrics_include_unseen_prediction_label(self):
        result = compute_metrics(["happy", "sad"], ["happy", "neutral"])
        self.assertEqual(result["labels"], ["happy", "neutral", "sad"])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["per_class"]["sad"]["recall"], 0.0)

    def test_invalid_prediction_is_not_a_macro_class_when_fixed_labels_are_given(self):
        result = compute_metrics(
            ["anger", "happy"],
            ["anger", "__invalid__"],
            macro_labels=["anger", "happy"],
        )
        self.assertEqual(result["labels"], ["__invalid__", "anger", "happy"])
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["average_labels"], ["anger", "happy"])
        self.assertEqual(result["macro_avg"]["f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
