# 📰 AI-Powered Misinformation Detection & Trend Forecasting

### 🚀 End-to-End Machine Learning | NLP | Explainable AI | Streamlit Web App

---

## 🧩 Project Overview

Misinformation has become one of the biggest challenges in the digital age — spreading rapidly across social media and news platforms.  
This project builds an **AI-powered misinformation detection system** that:

- 🧠 **Classifies** whether a post/news item is misinformation or authentic  
- 🔍 **Explains** why the model made that prediction (using SHAP)  
- 📈 **Forecasts** future misinformation trends (using Facebook Prophet)  
- 💻 **Deploys** a user-friendly web interface (Streamlit)

---

## 🎯 Objectives

1. Detect misinformation from textual, behavioral, and credibility signals  
2. Provide transparent, interpretable predictions  
3. Forecast misinformation rate for upcoming months  
4. Deliver an interactive demo for end users (students, researchers, journalists)

---

## 🗃️ Dataset Description

**Dataset:** 500 simulated news & social media posts (2024–2025)  
**Target variable:** `is_misinformation` (0 = authentic, 1 = misinformation)  
**Shape:** 500 rows × 31 columns

| Feature Type | Examples | Description |
|---------------|-----------|-------------|
| 🕓 Temporal | `date`, `month`, `weekday` | Post timing |
| 💬 Text | `text`, `text_length`, `token_count` | Main content |
| 📊 Engagement | `likes`, `shares`, `comments`, `engagement` | User interactions |
| ❤️ Content Quality | `sentiment_score`, `toxicity_score`, `readability_score` | Linguistic characteristics |
| 🔗 Credibility | `source_domain_reliability`, `embedding_sim_to_facts`, `factcheck_verdict` | Fact-check indicators |

---