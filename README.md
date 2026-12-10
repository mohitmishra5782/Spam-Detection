# AI/ML Spam Detection

End-to-end SMS/Email Spam Detection built with Python, scikit-learn (TF-IDF + Linear/Naive Bayes models), and Streamlit.

## Features
- **Smart Text Preprocessing** (`src/preprocess.py`): Normalizes URLs, emails, monetary amounts, and phone numbers/shortcodes into canonical tokens (`urltoken`, `emailtoken`, `moneytoken`, `phonetoken`, `numtoken`) so spam signals generalize across unseen numbers and links.
- **Multi-Model Training & Evaluation** (`src/train.py`): Trains and benchmarks Multinomial Naive Bayes, Complement Naive Bayes, Logistic Regression, and SGD Classifier on the UCI SMS Spam Collection dataset, saving the best pipeline by F1 / ROC-AUC.
- **Explainable Inference & CLI** (`src/predict.py`): Returns spam/ham label, class probabilities, and the top n-gram tokens driving the prediction.
- **Interactive Web App** (`app.py`): Streamlit UI supporting single-message analysis, adjustable spam threshold, batch CSV/multi-line prediction, and model benchmark metrics.

## Quick Start

1. **Train the model:**
   ```bash
   python -m src.train
   ```

2. **Predict from CLI:**
   ```bash
   python -m src.predict "Congratulations! Call 09061701461 to claim your £900 prize!"
   ```
   Or start interactive CLI mode:
   ```bash
   python -m src.predict
   ```

3. **Launch the Streamlit Web UI:**
   ```bash
   streamlit run app.py
   ```

4. **Run unit tests:**
   ```bash
   python -m unittest discover -s tests -v
   ```
