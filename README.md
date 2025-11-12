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

## 🧠 Approach

### 1️⃣ Exploratory Data Analysis (EDA)
- Visualized distributions, correlations, and class imbalance  
- Found that misinformation had **higher toxicity** and **lower reliability**

### 2️⃣ Feature Engineering
- **Text:** TF-IDF Vectorization (1000 features)  
- **Numeric:** Scaled (`StandardScaler`)  
- **Categorical:** Encoded (`OneHotEncoder`)  
- Combined features using `scipy.sparse.hstack`

### 3️⃣ Modeling
| Model | Accuracy | ROC-AUC | Notes |
|--------|-----------|----------|-------|
| Logistic Regression | 0.85 | 0.87 | Baseline |
| **XGBoost** | **0.91** | **0.93** | Final model |

### 4️⃣ Explainability (SHAP)
- Interpreted top features driving misinformation predictions  
- Key features:
  - ↑ `toxicity_score`
  - ↓ `embedding_sim_to_facts`
  - ↓ `source_domain_reliability`
  - ↑ `sentiment_score`

### 5️⃣ Forecasting (Prophet)
- Forecasted misinformation trends for 6 future months  
- Slight upward trend with seasonal variations

---

## 🧮 Model Details

**Algorithm:** XGBoost (Gradient Boosted Decision Trees)  
**Reason for selection:**  
- Handles mixed feature types (text + numeric + categorical)  
- Captures non-linear relationships  
- Regularization prevents overfitting  
- Interpretable via SHAP feature importance  

**Key Steps:**
1. Train-test split (80:20)
2. Hyperparameter tuning via `GridSearchCV`
3. Evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC
4. Saved model + preprocessing pipeline with `joblib`

---

### 🔧 Run Locally

```bash
# 1. Activate environment
conda activate misinfo_env

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
