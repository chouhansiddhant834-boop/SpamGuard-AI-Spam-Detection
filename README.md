# SpamGuard AI — Email & SMS Spam Detection

## What this project does
Classifies message text as `spam` or `ham` using NLP and supervised machine learning. It compares Multinomial Naive Bayes, Logistic Regression and Linear SVM, saves the best model, and provides a Streamlit interface for single-message and batch CSV predictions.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this folder.
3. Install dependencies:
   `pip install -r requirements.txt`
4. Train and evaluate:
   `python train_model.py`
5. Launch the interface:
   `streamlit run app.py`

The first training run downloads the UCI SMS Spam Collection dataset. Internet access is required unless you place the extracted `SMSSpamCollection` file in `data/`.

## Optional labelled email dataset
Place a CSV at `data/email_dataset.csv` with:
- `text` (or `message` / `email`)
- `label` (values such as `spam` and `ham`; `legitimate` is also accepted)

The email CSV is combined with the SMS dataset. Make sure you have permission to use the data and remove personal information.

## Outputs
- `models/spam_detector.joblib`: trained best model
- `models/best_model.txt`: selected algorithm
- `outputs/model_comparison.csv`: test metrics
- `outputs/confusion_matrix_*.png`: confusion matrices
- `outputs/run_summary.json`: actual run summary

## Google Colab
Upload this project folder or copy `train_model.py` into a notebook cell using `%run train_model.py`. For the interface, run `streamlit run app.py` in a local environment or adapt it for a hosted Streamlit deployment.

## Important limitations
- The default public dataset is SMS-focused. Email detection is enabled by adding a separately labelled email CSV; it is not valid to claim email-specific performance without such data.
- A message classified as ham is not guaranteed safe. The model does not verify sender identity, URLs, attachments or malicious payloads.
- Dataset performance may not generalise to current spam campaigns, other languages or domains.
- Do not use this as the sole basis for security decisions.
