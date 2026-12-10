"""Streamlit web application for AI/ML Spam Detection."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import load_model, predict_batch, predict_message
from src.train import DEFAULT_METRICS_PATH, DEFAULT_MODEL_PATH, train_and_evaluate

st.set_page_config(
    page_title="AI/ML Spam Detector",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def get_model():
    if not DEFAULT_MODEL_PATH.exists():
        train_and_evaluate()
    return load_model(DEFAULT_MODEL_PATH)


def get_metrics() -> dict:
    if not DEFAULT_METRICS_PATH.exists():
        train_and_evaluate()
    return json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))


SAMPLES = {
    "Spam - Prize Winner": "WINNER!! As a valued network customer you have been selected to receive a £900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only.",
    "Spam - Phishing Link": "URGENT: Your bank account has been suspended. Verify your KYC immediately at http://bit.ly/verify-kyc-now to avoid permanent block.",
    "Spam - Free Offer": "Congratulations! You won a FREE iPhone 16 Pro! Text WIN to 87121 now or pay Rs. 99 shipping at www.claim-prize-now.com",
    "Ham - Casual Chat": "Hey, are we still meeting at 6pm near the metro station? Let me know when you leave office.",
    "Ham - Work Update": "Hi team, I have pushed the latest bug fixes to the repository. Please review the pull request before 4 PM.",
}


def main() -> None:
    st.title("AI/ML Spam Detection")
    st.caption("TF-IDF + scikit-learn classification with token-level explainability")

    model = get_model()
    metrics = get_metrics()

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider(
            "Spam Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
            help="Messages with spam probability >= threshold are classified as SPAM.",
        )

        st.divider()
        st.subheader("Active Model")
        st.write(f"**{metrics.get('best_model', 'Unknown')}**")
        dataset_info = metrics.get("dataset", {})
        if dataset_info:
            st.write(
                f"Unique samples: `{dataset_info.get('unique_rows', 0)}` "
                f"(Spam: `{dataset_info.get('spam_count', 0)}`, Ham: `{dataset_info.get('ham_count', 0)}`)"
            )

        st.divider()
        st.subheader("Try Sample Messages")
        for label, sample_text in SAMPLES.items():
            if st.button(label, use_container_width=True):
                st.session_state["input_message"] = sample_text

    tab_single, tab_batch, tab_metrics = st.tabs(
        ["Single Message", "Batch Prediction", "Model Performance"]
    )

    with tab_single:
        message = st.text_area(
            "Enter an SMS or email message to analyze:",
            key="input_message",
            height=140,
            placeholder="Paste an SMS or email message here...",
        )

        if st.button("Analyze Message", type="primary"):
            if not message.strip():
                st.warning("Please enter a message first.")
            else:
                result = predict_message(message, pipeline=model, threshold=threshold)
                col1, col2, col3 = st.columns(3)
                col1.metric("Prediction", result["label"].upper())
                col2.metric("Spam Probability", f"{result['spam_probability']:.2%}")
                col3.metric("Ham Probability", f"{result['ham_probability']:.2%}")

                st.progress(min(max(result["spam_probability"], 0.0), 1.0))

                if result["is_spam"]:
                    st.error("SPAM detected! Be cautious of links, phone numbers, or urgent claims.")
                else:
                    st.success("Looks like a legitimate (HAM) message.")

                with st.expander("Explainability & Normalized Text", expanded=True):
                    st.write("**Normalized tokens:**", f"`{result['cleaned_text']}`")
                    if result["top_signals"]:
                        st.write("**Top contributing n-grams:**")
                        signals_df = pd.DataFrame(result["top_signals"])
                        st.dataframe(signals_df, use_container_width=True, hide_index=True)

    with tab_batch:
        st.write("Paste multiple messages (one per line) or upload a CSV with a `message` column.")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        batch_text = st.text_area("Or paste one message per line:", height=140)

        if st.button("Run Batch Prediction"):
            messages: list[str] = []
            if uploaded_file is not None:
                try:
                    df_in = pd.read_csv(uploaded_file)
                    if "message" not in df_in.columns:
                        st.error("Uploaded CSV must contain a `message` column.")
                    else:
                        messages = (
                            df_in["message"]
                            .dropna()
                            .astype(str)
                            .map(str.strip)
                            .loc[lambda values: values.ne("")]
                            .tolist()
                        )
                except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
                    st.error(f"Could not read the uploaded CSV: {exc}")
            elif batch_text.strip():
                messages = [line.strip() for line in batch_text.splitlines() if line.strip()]

            if messages:
                preds = predict_batch(messages, pipeline=model, threshold=threshold)
                out_df = pd.DataFrame(
                    [
                        {
                            "message": msg,
                            "prediction": res["label"].upper(),
                            "spam_probability": res["spam_probability"],
                        }
                        for msg, res in zip(messages, preds)
                    ]
                )
                spam_total = int((out_df["prediction"] == "SPAM").sum())
                st.write(f"Classified **{len(out_df)}** messages — **{spam_total}** SPAM, **{len(out_df) - spam_total}** HAM.")
                st.dataframe(out_df, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv",
                    mime="text/csv",
                )
            elif uploaded_file is None:
                st.warning("Provide lines of text or upload a CSV file.")

    with tab_metrics:
        st.subheader("Candidate Model Benchmark (Test Set)")
        models_data = metrics.get("models", {})
        if models_data:
            rows = []
            for model_name, vals in models_data.items():
                rows.append(
                    {
                        "Model": model_name,
                        "Accuracy": vals["accuracy"],
                        "Precision": vals["precision"],
                        "Recall": vals["recall"],
                        "F1 Score": vals["f1"],
                        "ROC-AUC": vals["roc_auc"],
                    }
                )
            bench_df = pd.DataFrame(rows).sort_values(by="F1 Score", ascending=False)
            st.dataframe(bench_df, use_container_width=True, hide_index=True)

            best_name = metrics.get("best_model")
            if best_name in models_data:
                cm = models_data[best_name]["confusion_matrix"]
                st.subheader(f"Confusion Matrix — {best_name}")
                cm_df = pd.DataFrame(
                    cm,
                    index=["Actual HAM", "Actual SPAM"],
                    columns=["Predicted HAM", "Predicted SPAM"],
                )
                st.table(cm_df)


if __name__ == "__main__":
    main()
