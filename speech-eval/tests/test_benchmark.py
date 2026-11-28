import tempfile
import unittest
from pathlib import Path

from finegrained_speech_eval.benchmark import normalize_prediction, validate_manifest, write_typical_confusions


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

    def test_top_confusions_exclude_invalid_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            write_typical_confusions(output, {
                "model": [
                    {"sample_id": "a", "true_label": "anger", "emotion": "neutral"},
                    {"sample_id": "b", "true_label": "anger", "emotion": "neutral"},
                    {"sample_id": "c", "true_label": "sad", "emotion": "__invalid__"},
                ]
            })
            import json
            result = json.loads((output / "typical_top2_confusions.json").read_text(encoding="utf-8"))
            self.assertEqual(result[0]["top_confusions"][0]["count"], 2)
            self.assertEqual(result[0]["top_confusions"][0]["predicted_label"], "neutral")


if __name__ == "__main__":
    unittest.main()
