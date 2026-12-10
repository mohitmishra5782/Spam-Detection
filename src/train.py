"""Training and evaluation pipeline for the AI/ML Spam Detection model."""

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "SMSSpamCollection"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "spam_pipeline.joblib"
DEFAULT_METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"


def load_dataset(data_path: Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load and validate a spam/ham dataset from TSV or CSV format."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")

    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path, encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
        elif not {"label", "message"}.issubset(df.columns):
            raise ValueError("CSV dataset must contain 'label' and 'message' (or 'v1', 'v2') columns.")
    else:
        df = pd.read_csv(
            data_path,
            sep="\t",
            header=None,
            names=["label", "message"],
            encoding="utf-8",
            on_bad_lines="skip",
        )

    df = df.dropna(subset=["label", "message"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df["message"] = df["message"].astype(str).str.strip()
    df = df[df["label"].isin(["ham", "spam"]) & (df["message"].str.len() > 0)]
    df["target"] = (df["label"] == "spam").astype(int)
    return df


def build_candidate_models() -> dict[str, Any]:
    """Return candidate classifiers supporting probability predictions."""
    return {
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Complement Naive Bayes": ComplementNB(alpha=0.5),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            C=2.0,
            class_weight="balanced",
            random_state=42,
        ),
        "SGD Classifier (Log-Loss)": SGDClassifier(
            loss="log_loss",
            alpha=1e-4,
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
    }


def make_pipeline(classifier: Any) -> Pipeline:
    """Create a TF-IDF + classifier scikit-learn pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                ),
            ),
            ("clf", classifier),
        ]
    )


def evaluate_pipeline(pipeline: Pipeline, X_test: pd.Series, y_test: pd.Series) -> dict[str, Any]:
    """Compute classification metrics for a fitted spam detection pipeline."""
    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.classes_)
    if 1 not in classes:
        raise ValueError("The fitted model does not contain the spam class (1).")
    y_prob = pipeline.predict_proba(X_test)[:, classes.index(1)]
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "confusion_matrix": cm.tolist(),
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    metrics_path: Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train candidate models, select the best by F1/ROC-AUC, and persist artifacts."""
    raw_df = load_dataset(data_path)
    df = raw_df.drop_duplicates(subset=["label", "message"]).reset_index(drop=True)

    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be greater than 0 and less than 1.")
    if df["target"].nunique() != 2:
        raise ValueError("Training data must contain both ham and spam messages.")
    class_counts = df["target"].value_counts()
    if len(df) < 4 or int(class_counts.min()) < 2:
        raise ValueError(
            "At least two unique examples of each class (ham and spam) are required."
        )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            df["message"],
            df["target"],
            test_size=test_size,
            stratify=df["target"],
            random_state=random_state,
        )
    except ValueError as exc:
        raise ValueError(
            "Dataset is too small for the selected test_size. Add more ham/spam "
            "examples or choose a larger test_size."
        ) from exc

    results: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}

    for name, classifier in build_candidate_models().items():
        pipeline = make_pipeline(classifier)
        pipeline.fit(X_train, y_train)
        results[name] = evaluate_pipeline(pipeline, X_test, y_test)
        fitted_pipelines[name] = pipeline

    best_model_name = max(
        results,
        key=lambda name: (results[name]["f1"], results[name]["roc_auc"]),
    )
    best_pipeline = fitted_pipelines[best_model_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    summary = {
        "dataset": {
            "raw_rows": int(len(raw_df)),
            "unique_rows": int(len(df)),
            "spam_count": int((df["target"] == 1).sum()),
            "ham_count": int((df["target"] == 0).sum()),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
        },
        "best_model": best_model_name,
        "models": results,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate spam detection models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to dataset file.")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Path to save model.")
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH, help="Path to save metrics.")
    args = parser.parse_args()

    summary = train_and_evaluate(
        data_path=args.data,
        model_path=args.model_out,
        metrics_path=args.metrics_out,
    )
    print(f"Dataset: {summary['dataset']}")
    print(f"Best model: {summary['best_model']}")
    for name, metrics in summary["models"].items():
        print(
            f"  - {name}: F1={metrics['f1']:.4f}, Acc={metrics['accuracy']:.4f}, "
            f"Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}, AUC={metrics['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    main()
