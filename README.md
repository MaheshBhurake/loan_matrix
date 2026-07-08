# 🏦 LoanMatrix: An Ensemble Machine Learning Framework for Automated Loan Approval Prediction

[![Streamlit App](https://static.streamlit.io/badge_svg.svg)](https://share.streamlit.io/)
[![Published in IJSRT](https://img.shields.io/badge/Published%20in-IJSRT-blue.svg)](#publication)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](#copyright)

An automated loan decision system leveraging advanced gradient boosting algorithms to enhance prediction accuracy and operational efficiency. The framework systematically evaluates multiple machine learning approaches (LightGBM, CatBoost, and a stacked ensemble architecture) and incorporates SHAP (SHapley Additive exPlanations) for explainable and transparent regulatory-compliant predictions.

---

## 🔗 Live Application
👉 **[Launch Live Web App on Streamlit Community Cloud](https://share.streamlit.io/)** *(Replace with your actual deployed URL)*

---

## 📄 Publication
This research has been published in the **International Journal of Scientific Research and Technology (IJSRT)**.

### Authors
* **Mahesh Raghunath Bhurake** (Department of Master of Computer Applications, Finolex Academy of Management and Technology, Ratnagiri, Maharashtra, India)
* **Amit Sunil Marchande** (Department of Master of Computer Applications, Finolex Academy of Management and Technology, Ratnagiri, Maharashtra, India)
* **Prof. Tejas V. Joshi** (Department of Computer Science, Finolex Academy of Management and Technology, Ratnagiri, Maharashtra, India)

---

## ✨ Features
* **Automated Credit Risk Assessment:** Real-time loan eligibility prediction.
* **Explainable AI (XAI):** Integrated SHAP tooltips and visual aids explaining the features influencing the risk assessment.
* **Dynamic Indicators:** Computes monthly income, estimated EMI, Debt-to-Income (EMI Ratio), and Loan-to-Income ratios instantly.
* **CIBIL Score Mapping:** Seamlessly maps Indian Credit Rating Scores (300-900) to Kaggle credit risk grades.
* **Premium Glassmorphic UI:** Modern Dark Mode interface built using Streamlit and custom CSS styling.

---

## 📊 Model Performance & Evaluation

The LightGBM classifier achieves state-of-the-art results:
* **Accuracy:** 91.29%
* **F1-Score:** 82.37%
* **AUC-ROC:** 0.9771

### Confusion Matrix
![Confusion Matrix](Loan/confusion_matrix.png)

### Performance Evaluation
![Performance Evaluation](Loan/performance_evaluation.png)

### ROC Curves
![ROC Curves](Loan/roc_curves.png)

---

## 🚀 How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/MaheshBhurake/loan_matrix.git
cd loan_matrix
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit dashboard
```bash
streamlit run Loan/app.py
```

---

## ⚙️ Deployment to Streamlit Community Cloud (Free Hosting)

1. Go to [Streamlit Share](https://share.streamlit.io/).
2. Connect your GitHub account.
3. Click **New app** and specify:
   * **Repository:** `MaheshBhurake/loan_matrix`
   * **Branch:** `main`
   * **Main file path:** `Loan/app.py`
4. Click **Deploy!**

---

## ⚖️ Copyright & License

Copyright (c) maheshbhurake2003. All rights reserved.

Licensed under the [MIT License](LICENSE) (or default repository licensing terms).
