import streamlit as st
import pandas as pd
import numpy as np
import string
import nltk
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import matplotlib.pyplot as plt

# ---- Initialize ----
nltk.download('stopwords')
ps = PorterStemmer()

# ---- Load saved model and vectorizer ----
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

# ---- Helper: text transformation ----
def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    y = []
    for i in text:
        if i.isalnum():
            y.append(i)
    text = y[:]
    y.clear()
    for i in text:
        if i not in stopwords.words('english') and i not in string.punctuation:
            y.append(ps.stem(i))
    return " ".join(y)

# ---- Streamlit page setup ----
st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="wide")
st.title("📩 SMS Spam Classifier App")

st.markdown("""
This app detects whether a message is **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP)  
and a pre-trained Machine Learning model.  
You can analyze a single message or upload a CSV file for bulk detection.
""")

# ---- Sidebar navigation ----
menu = st.sidebar.radio("Choose an option", ["📩 Single Message", "📁 Bulk Prediction"])

# ---- Single Message ----
if menu == "📩 Single Message":
    st.subheader("🔍 Single Message Prediction")
    input_sms = st.text_area("Enter your message:")

    if st.button("Predict"):
        if input_sms.strip() == "":
            st.warning("⚠️ Please enter a message first.")
        else:
            transformed_sms = transform_text(input_sms)
            vector_input = tfidf.transform([transformed_sms])
            result = model.predict(vector_input)[0]

            if result == 1:
                st.error("🚨 Spam Message Detected!")
            else:
                st.success("✅ This is a Ham (Not Spam) Message.")

# ---- Bulk Prediction ----
elif menu == "📁 Bulk Prediction":
    st.subheader("📁 Bulk Spam Detection")
    uploaded_file = st.file_uploader("Upload a CSV file (we’ll auto-detect the message column)", type=["csv"])

    if uploaded_file is not None:
        try:
            df_bulk = pd.read_csv(uploaded_file, encoding='latin-1')
        except Exception as e:
            st.error(f"❌ Error reading file: {e}")
            st.stop()

        # ---- Auto-detect message column ----
        message_col = None
        for col in df_bulk.columns:
            if df_bulk[col].dtype == 'object' and df_bulk[col].astype(str).str.len().mean() > 15:
                message_col = col
                break

        if message_col is None:
            st.error("❌ Could not detect a valid column containing messages.")
        else:
            st.success(f"✅ Detected message column: **{message_col}**")

            df_bulk['transformed_text'] = df_bulk[message_col].astype(str).apply(transform_text)
            vector_input = tfidf.transform(df_bulk['transformed_text'])
            df_bulk['Prediction'] = model.predict(vector_input)
            df_bulk['Prediction'] = df_bulk['Prediction'].map({1: 'Spam', 0: 'Ham'})

            # ---- Display results ----
            st.write("### 🧾 Preview of Predictions:")
            st.dataframe(df_bulk[[message_col, 'Prediction']].head(20))

            # ---- Visualization ----
            st.write("### 📊 Spam vs Ham Distribution:")
            counts = df_bulk['Prediction'].value_counts()
            fig, ax = plt.subplots()
            ax.bar(counts.index, counts.values)
            ax.set_xlabel("Category")
            ax.set_ylabel("Count")
            ax.set_title("Spam vs Ham Messages")
            st.pyplot(fig)

            # ---- Download results ----
            csv = df_bulk.to_csv(index=False).encode('utf-8')
            st.download_button("📥 Download Results", data=csv, file_name="spam_predictions.csv")

st.markdown("---")
st.caption("🚀 Built with Streamlit | NLP | Scikit-learn")
