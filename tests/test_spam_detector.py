"""Unit tests for preprocessing, training, and spam prediction."""

import tempfile
import unittest
from pathlib import Path

from src.predict import load_model, predict_batch, predict_message
from src.preprocess import clean_text
from src.train import DEFAULT_MODEL_PATH, train_and_evaluate


class TestPreprocess(unittest.TestCase):
    def test_normalizes_urls_money_and_phones(self):
        raw = "Win £900 now! Call 09061701461 or visit https://spam.example.com"
        cleaned = clean_text(raw)
        self.assertIn("moneytoken", cleaned)
        self.assertIn("phonetoken", cleaned)
        self.assertIn("urltoken", cleaned)
        self.assertEqual(cleaned, cleaned.lower())

    def test_handles_non_string_and_empty(self):
        self.assertEqual(clean_text(""), "")
        self.assertEqual(clean_text(None), "")  # type: ignore[arg-type]


class TestTrainingAndPrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_MODEL_PATH.exists():
            train_and_evaluate()
        cls.model = load_model(DEFAULT_MODEL_PATH)

    def test_detects_clear_spam(self):
        msg = (
            "WINNER!! You have been selected to receive a £900 prize reward! "
            "Call 09061701461 now to claim your FREE reward!"
        )
        res = predict_message(msg, pipeline=self.model)
        self.assertTrue(res["is_spam"])
        self.assertEqual(res["label"], "spam")
        self.assertGreater(res["spam_probability"], 0.7)
        self.assertGreater(len(res["top_signals"]), 0)

    def test_detects_clear_ham(self):
        msg = "Hey, I will reach home in 20 minutes. Please keep dinner ready."
        res = predict_message(msg, pipeline=self.model)
        self.assertFalse(res["is_spam"])
        self.assertEqual(res["label"], "ham")
        self.assertLess(res["spam_probability"], 0.4)

    def test_empty_message_is_not_misclassified_as_ham(self):
        res = predict_message("   ", pipeline=self.model)
        self.assertEqual(res["label"], "invalid")
        self.assertIsNone(res["spam_probability"])
        self.assertIsNone(res["ham_probability"])

    def test_invalid_threshold_is_rejected(self):
        with self.assertRaises(ValueError):
            predict_message("Hello there", pipeline=self.model, threshold=1.5)

    def test_batch_prediction_returns_matching_length(self):
        msgs = [
            "Free entry to win cash prize! Text WIN to 87121",
            "See you at the meeting tomorrow morning.",
            "   ",
        ]
        results = predict_batch(msgs, pipeline=self.model)
        self.assertEqual(len(results), 3)
        self.assertTrue(results[0]["is_spam"])
        self.assertFalse(results[1]["is_spam"])
        self.assertEqual(results[2]["label"], "invalid")

    def test_train_on_custom_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            csv_path = tmp / "sample.csv"
            rows = ["label,message"]
            for i in range(15):
                rows.append(f'spam,"Win FREE £{100 + i} prize now call 0906170146{i % 10}"')
                rows.append(f'ham,"Hey friend let us meet for lunch at {i + 1} pm today"')
            csv_path.write_text("\n".join(rows), encoding="utf-8")

            model_path = tmp / "model.joblib"
            metrics_path = tmp / "metrics.json"
            summary = train_and_evaluate(
                data_path=csv_path,
                model_path=model_path,
                metrics_path=metrics_path,
                test_size=0.2,
            )
            self.assertTrue(model_path.exists())
            self.assertTrue(metrics_path.exists())
            self.assertIn("best_model", summary)


if __name__ == "__main__":
    unittest.main()
