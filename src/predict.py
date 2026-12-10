"""Inference and explainability helpers for the Spam Detection pipeline."""

import argparse
import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text
from src.train import DEFAULT_MODEL_PATH


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the persisted scikit-learn spam detection pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run `python -m src.train` first."
        )
    return joblib.load(model_path)


def _extract_top_signals(
    pipeline: Pipeline,
    message: str,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Compute top active n-gram contributions driving the spam/ham score."""
    vectorizer = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    vector = vectorizer.transform([message])
    nonzero_indices = vector.nonzero()[1]

    if len(nonzero_indices) == 0:
        return []

    classes = list(pipeline.classes_)
    if 0 not in classes or 1 not in classes:
        return []
    spam_index = classes.index(1)
    ham_index = classes.index(0)

    if hasattr(clf, "coef_"):
        # Linear classifiers orient coef_ toward classes_[1].
        weights = clf.coef_[0] if spam_index == 1 else -clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_") and clf.feature_log_prob_.shape[0] >= 2:
        # Convert the model's class ordering into a positive spam direction.
        if clf.__class__.__name__ == "ComplementNB":
            weights = clf.feature_log_prob_[ham_index] - clf.feature_log_prob_[spam_index]
        else:
            weights = clf.feature_log_prob_[spam_index] - clf.feature_log_prob_[ham_index]
    else:
        return []

    feature_names = vectorizer.get_feature_names_out()
    contributions = []
    for idx in nonzero_indices:
        score = float(vector[0, idx] * weights[idx])
        contributions.append(
            {
                "token": str(feature_names[idx]),
                "impact": round(score, 4),
                "direction": "spam" if score >= 0 else "ham",
            }
        )

    contributions.sort(key=lambda item: abs(item["impact"]), reverse=True)
    return contributions[:top_k]


def predict_message(
    message: str,
    pipeline: Pipeline | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Predict whether a single message is spam or ham with probability and token signals."""
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a finite number between 0.0 and 1.0")

    model = pipeline if pipeline is not None else load_model()
    cleaned = clean_text(message)
    if not cleaned:
        return {
            "label": "invalid",
            "is_spam": False,
            "spam_probability": None,
            "ham_probability": None,
            "cleaned_text": cleaned,
            "top_signals": [],
        }

    if not hasattr(model, "classes_"):
        raise ValueError("The loaded model does not expose class labels.")

    classes = list(model.classes_)
    if 0 not in classes or 1 not in classes:
        raise ValueError(
            "The spam model must be trained with both classes: 0 (ham) and 1 (spam)."
        )

    probs = model.predict_proba([message])[0]
    ham_prob = float(probs[classes.index(0)])
    spam_prob = float(probs[classes.index(1)])
    is_spam = spam_prob >= threshold

    return {
        "label": "spam" if is_spam else "ham",
        "is_spam": is_spam,
        "spam_probability": round(spam_prob, 4),
        "ham_probability": round(ham_prob, 4),
        "cleaned_text": cleaned,
        "top_signals": _extract_top_signals(model, message),
    }


def predict_batch(
    messages: list[str],
    pipeline: Pipeline | None = None,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Predict spam/ham labels and probabilities for a list of messages."""
    if not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be a finite number between 0.0 and 1.0")
    model = pipeline if pipeline is not None else load_model()
    return [predict_message(msg, pipeline=model, threshold=threshold) for msg in messages]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict whether an SMS/email is spam or ham.")
    parser.add_argument("message", nargs="?", help="Message text to classify.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to joblib model.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Spam probability threshold.")
    args = parser.parse_args()

    model = load_model(args.model)

    if args.message is not None:
        result = predict_message(args.message, pipeline=model, threshold=args.threshold)
        if result["label"] == "invalid":
            print("Please provide a non-empty message.")
            return
        print(
            f"Prediction: {result['label'].upper()} "
            f"(spam={result['spam_probability']:.2%}, ham={result['ham_probability']:.2%})"
        )
        if result["top_signals"]:
            signals = ", ".join(f"{s['token']} ({s['impact']:+.3f})" for s in result["top_signals"])
            print(f"Top signals: {signals}")
        return

    print("Interactive Spam Detector (type 'exit' to quit):")
    while True:
        try:
            text = input("\nMessage> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text or text.lower() in {"exit", "quit"}:
            break
        result = predict_message(text, pipeline=model, threshold=args.threshold)
        print(f"-> {result['label'].upper()} (spam={result['spam_probability']:.2%})")


if __name__ == "__main__":
    main()
