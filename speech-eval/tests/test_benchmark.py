import tempfile
import unittest
from pathlib import Path

from finegrained_speech_eval.benchmark import normalize_prediction, validate_manifest


class BenchmarkTests(unittest.TestCase):
    def test_invalid_model_response_is_counted_as_invalid_prediction(self):
        manifest = {"a": {"sample_id": "a", "true_label": "happy", "intensity": "High"}}
        actual = normalize_prediction({"sample_id": "a", "emotion": "joy"}, manifest, "model")
        self.assertEqual(actual["emotion"], "__invalid__")
        self.assertFalse(actual["valid_json"])

    def test_strict_manifest_requires_task_distribution(self):
        records = [{"sample_id": str(i), "true_label": "happy"} for i in range(120)]
        with self.assertRaises(ValueError):
            validate_manifest(records, strict=True)


if __name__ == "__main__":
    unittest.main()
