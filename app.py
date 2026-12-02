from pathlib import Path
import io
import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "spam_detector.joblib"

st.set_page_config(page_title="SpamGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ SpamGuard AI")
st.caption("Machine-learning-based Email & SMS Spam Detection")
st.info("Educational demonstration. A 'ham' result does not prove that a sender, link, attachment, or message is safe.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. First run: python train_model.py")
    st.stop()

model = joblib.load(MODEL_PATH)
tab1, tab2, tab3 = st.tabs(["Single Message", "Batch CSV", "About the Model"])

with tab1:
    st.subheader("Check a message")
    message = st.text_area("Paste an SMS or email body", height=180,
                           placeholder="Enter the message text here...")
    if st.button("Analyse Message", type="primary"):
        if not message.strip():
            st.warning("Please enter a message.")
        else:
            prediction = model.predict([message])[0]
            if prediction == "spam":
                st.error("Prediction: SPAM")
            else:
                st.success("Prediction: HAM (not classified as spam)")
            st.caption("This is a model prediction, not a guarantee of message safety.")

with tab2:
    st.subheader("Batch classification")
    st.write("Upload a CSV containing a column named `text`, `message`, or `email`.")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded)
            text_col = next((c for c in df.columns if c.lower() in ["text", "message", "email"]), None)
            if not text_col:
                st.error("CSV needs a text, message, or email column.")
            else:
                df["prediction"] = model.predict(df[text_col].fillna("").astype(str))
                st.dataframe(df, use_container_width=True)
                st.download_button("Download predictions",
                    df.to_csv(index=False).encode("utf-8"),
                    file_name="spam_predictions.csv", mime="text/csv")
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

with tab3:
    st.subheader("Model information")
    best_file = ROOT / "models" / "best_model.txt"
    best_name = best_file.read_text().strip() if best_file.exists() else "Saved classifier"
    st.write(f"**Selected model:** {best_name}")
    st.write("Text is converted into numerical TF-IDF features. A supervised classifier predicts spam or ham.")
    st.write("Training and evaluation metrics are available in the `outputs` folder after running `train_model.py`.")
    st.write("The standard dataset is the UCI SMS Spam Collection. Optional labelled email data can be placed at `data/email_dataset.csv`.")
