import streamlit as st
import joblib
from scipy.sparse import hstack, csr_matrix
import numpy as np

# Load pre-trained artifacts
model = joblib.load("models/xgb_model.joblib")
tfidf = joblib.load("models/tfidf_vectorizer.joblib")
scaler = joblib.load("models/scaler.joblib")
encoder = joblib.load("models/encoder.joblib")

st.set_page_config(page_title="Misinformation Detector", layout="wide")

st.title("📰 Misinformation Detection System")
st.write("Enter a post or article to check if it might be misinformation.")

# User input form
text = st.text_area("Enter post text:", height=150)
author_followers = st.number_input("Author followers", 0, 10000000, 500)
readability_score = st.slider("Readability score", 0.0, 100.0, 60.0)
sentiment_score = st.slider("Sentiment score", -1.0, 1.0, 0.0)
toxicity_score = st.slider("Toxicity score", 0.0, 1.0, 0.2)
embedding_sim_to_facts = st.slider("Similarity to factual sources", 0.0, 1.0, 0.5)
source_domain_reliability = st.slider("Source reliability", 0.0, 1.0, 0.8)
engagement = st.number_input("Engagement (likes+shares+comments)", 0, 100000, 100)
platform = st.selectbox("Platform", ["Twitter", "Reddit", "Facebook", "YouTube", "NewsSite"])
country = st.selectbox("Country", ["India", "USA", "UK", "Canada", "Other"])

if st.button("Analyze"):
    X_text = tfidf.transform([text])
    X_num = scaler.transform([[author_followers, readability_score,
                               sentiment_score, toxicity_score,
                               embedding_sim_to_facts, source_domain_reliability,
                               engagement]])
    X_cat = encoder.transform([[platform, country]])
    X_combined = hstack([X_text, csr_matrix(X_num), X_cat])
    proba = model.predict_proba(X_combined)[0][1]

    st.subheader("🔍 Prediction Result")
    st.write(f"**Predicted Misinformation Probability:** {proba:.2f}")

    if proba > 0.6:
        st.error("⚠️ Likely Misinformation")
    else:
        st.success("✅ Seems Authentic")
