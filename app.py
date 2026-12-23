"""
Streamlit App - E-commerce Product Category Classifier
Dataset: https://www.kaggle.com/datasets/saurabhshahane/ecommerce-text-classification
Run locally:  streamlit run app.py
"""
import re
import joblib
import nltk
import pandas as pd
import streamlit as st
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

st.set_page_config(page_title="Product Category Classifier", page_icon="🛒", layout="centered")


# ------------------------------------------------------------
# Load saved model + vectorizer (cached so they load only once)
# ------------------------------------------------------------
@st.cache_resource
def load_files():
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        nltk.download(pkg, quiet=True)
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    info = joblib.load("label_info.pkl")
    return model, vectorizer, info


model, vectorizer, info = load_files()

# ------------------------------------------------------------
# SAME cleaning function as in the training notebook
# ------------------------------------------------------------
STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text: str) -> str:
    """lowercase -> remove URLs/punctuation/numbers -> remove stopwords -> lemmatize."""
    text = str(text).lower()                           # 1. lowercasing
    text = re.sub(r"http\S+|www\.\S+", " ", text)       # 2. remove URLs
    text = re.sub(r"[^a-z\s]", " ", text)              # 3. remove punctuation, digits, symbols
    tokens = text.split()                              # 4. tokenization
    tokens = [t for t in tokens
              if t not in STOP_WORDS and len(t) > 1]   # 5. stopword + single-letter removal
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens] # 6. lemmatization
    return " ".join(tokens)


EMOJI = {"Books": "📚", "Clothing & Accessories": "👕", "Electronics": "🔌", "Household": "🏠"}
COLOR = {"Books": "#8e44ad", "Clothing & Accessories": "#e67e22",
         "Electronics": "#3498db", "Household": "#2ecc71"}

EXAMPLES = {
    "📚 Books": "A bestselling novel by an award winning author, paperback edition",
    "👕 Clothing": "Men's slim fit cotton casual shirt with full sleeves, machine washable",
    "🔌 Electronics": "Wireless bluetooth headphones with noise cancellation and USB charging",
    "🏠 Household": "Stainless steel kitchen storage container set with airtight lids",
}


def set_example(text):
    st.session_state["description"] = text


# ------------------------------------------------------------
# User interface
# ------------------------------------------------------------
st.title("🛒 E-commerce Product Category Classifier")
st.write("Type or paste a product description. The model predicts its category: "
         "**Books**, **Clothing & Accessories**, **Electronics** or **Household**.")

with st.sidebar:
    st.header("About")
    st.write(f"**Model:** {info['best_model_name']}")
    st.write("**Text representation:** TF-IDF (1-2 word phrases)")
    st.write("**Classes:** " + ", ".join(info["classes"]))
    st.write("**Dataset:** E-commerce Text Classification (Kaggle)")
    st.caption("NLP Semester Project - Multiclass Text Classification")

st.subheader("Try an example")
cols = st.columns(4)
for col, (label, text) in zip(cols, EXAMPLES.items()):
    col.button(label, on_click=set_example, args=(text,), use_container_width=True)

user_text = st.text_area("Enter a product description:", key="description", height=130,
                         placeholder="e.g. Cotton bedsheet with two pillow covers...")

if st.button("Predict Category", type="primary"):
    if not user_text.strip():
        st.warning("Please enter some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned:
            st.warning("Your text has no meaningful words after cleaning. Try a longer sentence.")
        else:
            X = vectorizer.transform([cleaned])
            pred = model.predict(X)[0]

            st.markdown("### Predicted class")
            st.markdown(
                f"<div style='padding:16px;border-radius:10px;text-align:center;"
                f"background:{COLOR.get(pred, '#888')}22;border:2px solid {COLOR.get(pred, '#888')};'>"
                f"<span style='font-size:32px;font-weight:700;'>"
                f"{EMOJI.get(pred, '')} {pred}</span></div>",
                unsafe_allow_html=True)

            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X)[0]
                st.markdown("### Confidence scores")
                prob_df = pd.DataFrame({"Class": model.classes_, "Probability": probs})
                for _, row in prob_df.sort_values("Probability", ascending=False).iterrows():
                    st.write(f"**{row['Class']}** - {row['Probability'] * 100:.1f}%")
                    st.progress(float(row["Probability"]))

            with st.expander("See how the text was preprocessed"):
                st.write("**Cleaned text:**", cleaned)
