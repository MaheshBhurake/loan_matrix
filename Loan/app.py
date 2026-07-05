# Copyright (c) maheshbhurake2003
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import shap
import matplotlib.pyplot as plt
from datetime import datetime

# ──────────────────────────────────────────────
# Page Config & Styles
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="LoanMatrix",
    page_icon="🏦",
    layout="wide",
)

# Custom CSS for Premium Glassmorphic Dark Theme
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Main Background - Slate/Indigo Space Theme */
    [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at top right, #111b36 0%, #0d1326 50%, #070914 100%);
        color: #e2e8f0;
    }
    
    [data-testid="stHeader"] {
        background: transparent;
    }
    
    /* Elegant Glassmorphic KPI Cards */
    .kpi-container {
        background: rgba(255, 255, 255, 0.04);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        padding: 1.5rem;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
    }
    
    .kpi-container:hover {
        transform: translateY(-4px);
        border-color: rgba(255, 255, 255, 0.2);
        box-shadow: 0 12px 40px 0 rgba(138, 43, 226, 0.25);
        background: rgba(255, 255, 255, 0.07);
    }
    
    /* Header Card - Premium Neon Purple Accent */
    .header-card {
        background: rgba(255, 255, 255, 0.02);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.4);
        margin-bottom: 2.5rem;
        text-align: center;
        border-bottom: 4px solid #8a2be2;
    }
    
    .header-title {
        font-size: 3.2rem;
        font-weight: 700;
        background: linear-gradient(to right, #a78bfa, #818cf8, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
        letter-spacing: -1px;
    }
    
    .header-subtitle {
        font-size: 1.2rem;
        font-weight: 300;
        color: #94a3b8;
    }
    
    /* Section Headers */
    .section-header {
        font-size: 1.6rem;
        font-weight: 600;
        color: #f1f5f9;
        margin-top: 2rem;
        margin-bottom: 1.2rem;
        display: flex;
        align-items: center;
        border-left: 5px solid #8a2be2;
        padding-left: 12px;
    }
    
    /* Inputs Custom Overrides */
    .stNumberInput input, .stSelectbox div {
        color: #f1f5f9 !important;
    }
    
    /* Button - Electric violet theme */
    div.stButton > button:first-child {
        background: linear-gradient(135deg, #8a2be2 0%, #4f46e5 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.9rem 2rem !important;
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        border-radius: 12px !important;
        box-shadow: 0 6px 20px rgba(138, 43, 226, 0.4) !important;
        transition: all 0.3s cubic-bezier(0.25, 0.8, 0.25, 1) !important;
    }
    
    div.stButton > button:first-child:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 10px 25px rgba(138, 43, 226, 0.6) !important;
        filter: brightness(1.1) !important;
    }
    </style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Header Display
# ──────────────────────────────────────────────
st.markdown("""
    <div class="header-card">
        <div class="header-title">🏦 LoanMatrix</div>
        <div class="header-subtitle">State-of-the-Art Machine Learning Credit Risk & Loan Eligibility Framework</div>
    </div>
""", unsafe_allow_html=True)

# Helper class to represent target classes and mappings for the app
class DummyLE:
    def __init__(self):
        self.classes_ = np.array(['NO DEFAULT', 'DEFAULT'])
    def transform(self, x):
        return np.array([1 if val == 'DEFAULT' else 0 for val in x])
    def inverse_transform(self, x):
        return np.array(['DEFAULT' if val == 1 else 'NO DEFAULT' for val in x])

# ──────────────────────────────────────────────
# Load Artifacts
# ──────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        model    = joblib.load(os.path.join(base_dir, 'model.pkl'))
        scaler   = joblib.load(os.path.join(base_dir, 'scaler.pkl'))
        le_dict  = joblib.load(os.path.join(base_dir, 'label_encoders.pkl'))
        return model, scaler, le_dict
    except Exception as e:
        st.error(f"Could not load model artifacts: {e}")
        return None, None, None

model, scaler, le_dict = load_artifacts()
if model is None:
    st.stop()

# Define numerical and categorical features
numerical_features   = ['customer_age', 'customer_income', 'employment_duration', 'loan_amnt', 'loan_int_rate', 'term_years', 'cred_hist_length', 'loan_to_income', 'emi_to_income']
categorical_features = ['home_ownership', 'loan_intent', 'loan_grade']

# ──────────────────────────────────────────────
# Currency Formatter
# ──────────────────────────────────────────────
# PPP conversion factor: 10 INR = 1 USD (aligns Indian Rupees values with US ML model training scale)
INR_TO_USD = 0.1

def inr_fmt(v):
    if v >= 1e7:   return f"₹{v/1e7:.2f} Cr"
    if v >= 1e5:   return f"₹{v/1e5:.2f} L"
    if v >= 1e3:   return f"₹{v/1e3:.1f} K"
    return f"₹{v:,.0f}"

# ──────────────────────────────────────────────
# Input Form
# ──────────────────────────────────────────────
st.markdown('<div class="section-header">📋 Enter Applicant Details</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)

with c1:
    customer_age        = st.number_input("Applicant Age (Years)", 18, 100, 30, step=1)
    customer_income     = st.number_input("Annual Income (₹)", 10000, value=500000, step=10000)
    employment_duration = st.slider("Employment Experience (Years)", 0.0, 45.0, 5.0, step=0.5)
    home_ownership      = st.selectbox("Home Ownership Status", le_dict['home_ownership'].classes_)

with c2:
    loan_amnt     = st.number_input("Requested Loan Amount (₹)", 5000, value=120000, step=5000)
    loan_int_rate = st.slider("Loan Interest Rate (APR %)", 3.0, 28.0, 11.5, step=0.1)
    term_years    = st.slider("Loan Tenure (Years)", 1, 30, 5)
    loan_intent   = st.selectbox("Loan Purpose / Intent", le_dict['loan_intent'].classes_)

with c3:
    cibil_score        = st.slider("CIBIL Score", 300, 900, 750, help="Indian Credit Rating Score (300-900)")
    # Map CIBIL Score to Kaggle credit risk grade under the hood
    if cibil_score >= 750:
        loan_grade = 'A'
        cibil_color = "#10b981" # Green
        cibil_label = "EXCELLENT"
        cibil_text = "🟢 Lowest default risk, prime credit status."
    elif cibil_score >= 700:
        loan_grade = 'B'
        cibil_color = "#eab308" # Yellow / Gold
        cibil_label = "GOOD"
        cibil_text = "🟡 Healthy credit profile, highly eligible."
    elif cibil_score >= 650:
        loan_grade = 'C'
        cibil_color = "#f97316" # Orange / Amber
        cibil_label = "FAIR"
        cibil_text = "🟠 Moderate credit history, acceptable risk."
    elif cibil_score >= 600:
        loan_grade = 'D'
        cibil_color = "#ef4444" # Red-orange
        cibil_label = "AVERAGE"
        cibil_text = "🔴 Elevated default risk, potential flags."
    else:
        loan_grade = 'E'
        cibil_color = "#dc2626" # Deep Red
        cibil_label = "POOR"
        cibil_text = "🔴 High credit risk, likely rejection."

    # Dynamic Colored Rating Line / Progress Bar
    st.markdown(f"""
        <div style='background: rgba(255,255,255,0.03); border-radius: 12px; padding: 12px; border: 1px solid rgba(255,255,255,0.05); border-left: 6px solid {cibil_color}; margin-top: 8px; margin-bottom: 12px;'>
            <div style='display:flex; justify-content:space-between; align-items:center;'>
                <span style='font-size:0.8rem; color:#94a3b8; font-weight:600;'>CIBIL STATUS</span>
                <span style='font-size:0.8rem; color:{cibil_color}; font-weight:700; background:rgba(255,255,255,0.05); padding: 2px 8px; border-radius:12px; border: 1px solid {cibil_color}44;'>{cibil_label}</span>
            </div>
            <div style='height: 5px; background: rgba(255,255,255,0.08); border-radius: 3px; margin: 8px 0;'>
                <div style='height: 100%; width: {((cibil_score - 300) / 600) * 100:.1f}%; background: {cibil_color}; border-radius: 3px; transition: width 0.3s ease;'></div>
            </div>
            <span style='font-size:0.75rem; color:#cbd5e1;'>{cibil_text}</span>
        </div>
    """, unsafe_allow_html=True)
        
    historical_default = st.selectbox("Historical Defaults on File?", ["No", "Yes"])
    cred_hist_length   = st.slider("Credit History Duration (Years)", 1, 40, 6)

st.markdown("---")

# ──────────────────────────────────────────────
# Enable automatic evaluation via query params for automated screenshots
auto_evaluate = False
hide_shap = False
try:
    if "evaluate" in st.query_params and st.query_params["evaluate"] == "true":
        auto_evaluate = True
    if "hide_shap" in st.query_params and st.query_params["hide_shap"] == "true":
        hide_shap = True
except:
    pass

if st.button("🔍 Check Loan Eligibility", type="primary", use_container_width=True) or auto_evaluate:
    current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    st.caption(f"Evaluation Timestamp: {current_time}")

    # Financial calculations
    monthly_income = customer_income / 12 if customer_income > 0 else 0
    r = (loan_int_rate / 100) / 12
    n = term_years * 12
    emi = (loan_amnt * r * (1 + r)**n) / ((1 + r)**n - 1) if loan_amnt > 0 and n > 0 and r > 0 else (loan_amnt / n if n > 0 else 0)
    emi_ratio  = emi / monthly_income if monthly_income > 0 else float('inf')
    loan_ratio = loan_amnt / customer_income if customer_income > 0 else float('inf')

    # Financial summary cards
    st.markdown('<div class="section-header">📊 Financial Indicators Summary</div>', unsafe_allow_html=True)
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""<div class="kpi-container">
            <span style='font-size:0.9rem;color:#94a3b8;font-weight:600;'>Monthly Income</span><br>
            <span style='font-size:1.6rem;color:#f1f5f9;font-weight:700;'>{inr_fmt(monthly_income)}</span>
        </div>""", unsafe_allow_html=True)
    with m2:
        st.markdown(f"""<div class="kpi-container">
            <span style='font-size:0.9rem;color:#94a3b8;font-weight:600;'>Estimated EMI</span><br>
            <span style='font-size:1.6rem;color:#f1f5f9;font-weight:700;'>{inr_fmt(emi)}</span>
        </div>""", unsafe_allow_html=True)
    with m3:
        st.markdown(f"""<div class="kpi-container">
            <span style='font-size:0.9rem;color:#94a3b8;font-weight:600;'>Debt-to-Income (EMI Ratio)</span><br>
            <span style='font-size:1.6rem;color:#f1f5f9;font-weight:700;'>{emi_ratio*100:.1f}%</span>
        </div>""", unsafe_allow_html=True)
    with m4:
        st.markdown(f"""<div class="kpi-container">
            <span style='font-size:0.9rem;color:#94a3b8;font-weight:600;'>Loan-to-Income Ratio</span><br>
            <span style='font-size:1.6rem;color:#f1f5f9;font-weight:700;'>{loan_ratio:.2f}x</span>
        </div>""", unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)

    # ══════════════════════════════════════════
    # STEP 1 — Hard Business Rules Filter
    # ══════════════════════════════════════════
    reject_reason = None
    reject_tips   = []

    if customer_income <= 0:
        reject_reason = "Annual Income must be greater than ₹0."
        reject_tips   = [
            "Provide a valid verifiable source of annual income.",
            "If self-employed, use net yearly profit after operations."
        ]
    elif historical_default == "Yes":
        reject_reason = "You have active historical defaults recorded on file."
        reject_tips   = [
            "🛡️ Standard regulatory compliance blocks automated loan approvals for active defaults.",
            "Obtain a clearance certificate or No Objection Certificate (NOC) proving old balances are settled, and reapply."
        ]
    elif cibil_score < 600:
        reject_reason = f"Your CIBIL Score ({cibil_score}) is below the minimum threshold of 600."
        reject_tips   = [
            "📈 Take measures to improve your credit score by clearing outstanding credit card dues and bills on time.",
            "Avoid making multiple hard credit inquiries in a short duration.",
            "🛡️ A CIBIL score between 300 and 599 represents a POOR credit profile. Most lenders require a minimum score of 600 for automated processing."
        ]
    elif employment_duration > customer_age - 14:
        reject_reason = f"Employment experience of **{employment_duration} years** is physically impossible for age **{customer_age}**."
        reject_tips   = [
            "Please review the age and employment duration fields.",
            "Ensure employment duration reflects actual legal working years."
        ]
    elif loan_amnt > 8 * customer_income:
        reject_reason = (f"Requested Loan Amount (**{inr_fmt(loan_amnt)}**) exceeds **8x your annual income** "
                         f"({inr_fmt(customer_income)}). This is beyond safe debt serviceability bounds.")
        reject_tips   = [
            f"Reduce the requested loan principal to below {inr_fmt(8 * customer_income)}.",
            "Add a co-applicant to increase the joint annual income pool."
        ]
    elif emi_ratio > 0.65:
        reject_reason = (f"EMI (**{inr_fmt(emi)}**) consumes **{emi_ratio*100:.1f}%** of your monthly income "
                         f"({inr_fmt(monthly_income)}). Standard banking ceiling is 65%.")
        reject_tips   = [
            f"Extend the loan tenure to {min(term_years + 5, 30)} years to reduce monthly obligations.",
            "Settle existing short-term revolving card debt before applying."
        ]

    if reject_reason:
        # Business Rule Reject
        st.error("## ❌  LOAN REJECTED (HARD BUSINESS FILTER)")
        st.markdown(f"**Reason:** {reject_reason}")
        st.markdown("---")
        st.subheader("📌 Recommended Corrective Actions:")
        for tip in reject_tips:
            st.markdown(f"- {tip}")
    else:
        # ══════════════════════════════════════════
        # STEP 2 — ML Model Predictor
        # ══════════════════════════════════════════
        # Construct dataframe matching the training schema
        # Align Indian Rupees input (₹) with the ML model's USD training distribution using PPP factor (INR_TO_USD)
        usd_income = customer_income * INR_TO_USD
        usd_loan_amnt = loan_amnt * INR_TO_USD
        
        # Scale-invariant ratio calculations
        loan_to_income = usd_loan_amnt / usd_income if usd_income > 0 else 0
        usd_monthly_income = usd_income / 12.0
        # Scale emi to USD for internal ratio alignment
        usd_emi = emi * INR_TO_USD
        emi_to_income = usd_emi / usd_monthly_income if usd_monthly_income > 0 else 0

        input_df = pd.DataFrame({
            'customer_age':         [customer_age],
            'customer_income':      [usd_income],
            'home_ownership':       [home_ownership],
            'employment_duration': [employment_duration],
            'loan_intent':          [loan_intent],
            'loan_grade':           [loan_grade],
            'loan_amnt':            [usd_loan_amnt],
            'loan_int_rate':        [loan_int_rate],
            'term_years':           [term_years],
            'cred_hist_length':     [cred_hist_length],
            'loan_to_income':       [loan_to_income],
            'emi_to_income':        [emi_to_income]
        })

        # Apply encoders and scaler
        encoded_df = input_df.copy()
        for col in categorical_features:
            encoded_df[col] = le_dict[col].transform(encoded_df[col])
        encoded_df[numerical_features] = scaler.transform(encoded_df[numerical_features])

        # Model predict
        is_ensemble = isinstance(model, dict) and model.get('type') == 'ensemble'
        if is_ensemble:
            lgb_model = model['LightGBM']
            cb_model  = model['CatBoost']
            p_default = (lgb_model.predict_proba(encoded_df)[0][1] +
                         cb_model.predict_proba(encoded_df)[0][1]) / 2.0
            shap_model = lgb_model
        else:
            p_default = model.predict_proba(encoded_df)[0][1]
            shap_model = model

        # Apply continuous log-odds CIBIL calibration to ensure every score point reacts smoothly
        if 0.0 < p_default < 1.0:
            log_odds = np.log(p_default / (1.0 - p_default))
            # 0.006 log-odds adjustment per point of CIBIL score around a baseline of 700
            log_odds_calibrated = log_odds - 0.006 * (cibil_score - 700)
            p_default = 1.0 / (1.0 + np.exp(-log_odds_calibrated))

        # In our mapping: 1 = DEFAULT (Reject), 0 = NO DEFAULT (Approve)
        pred_idx   = 1 if p_default >= 0.5 else 0
        pred_label = "Approved" if pred_idx == 0 else "Rejected"
        confidence = (1 - p_default) if pred_idx == 0 else p_default

        # Result Display Banner
        st.markdown('<div class="section-header">🤖 Machine Learning Assessment Verdict</div>', unsafe_allow_html=True)
        if pred_label == "Approved":
            st.success("## ✅  LOAN ELIGIBILITY: APPROVED")
            st.markdown(f"Your application has been classified as **Low Risk (No Default)** with **{confidence*100:.2f}% probability confidence**.")
            st.progress(float(confidence))
            st.markdown("---")

            st.subheader("📌 Key Strengths Supporting This Approval:")
            approval_reasons = []
            if cibil_score >= 700:
                approval_reasons.append(f"✅ **Excellent CIBIL Score ({cibil_score})** — maps to a high-quality credit grade ({loan_grade}) and indicates strong creditworthiness.")
            if p_default < 0.15:
                approval_reasons.append(f"✅ **Extremely Low Default Risk ({p_default*100:.1f}%)** — statistically highly creditworthy.")
            if emi_ratio <= 0.3:
                approval_reasons.append(f"✅ **Comfortable EMI Obligations ({emi_ratio*100:.1f}% of income)** — leaves sufficient disposable surplus.")
            if historical_default == "No":
                approval_reasons.append("✅ **Clean Credit History** — no recorded historical defaults on file.")
            if employment_duration >= 5:
                approval_reasons.append(f"✅ **Stable Employment Tenure ({employment_duration:.1f} years)** — provides strong occupational security.")
            for r in approval_reasons:
                st.markdown(f"- {r}")
        else:
            st.error("## ❌  LOAN ELIGIBILITY: REJECTED")
            st.markdown(f"Your application has been classified as **High Risk (Potential Default)** with **{confidence*100:.2f}% probability confidence**.")
            st.progress(float(confidence))
            st.markdown("---")

            st.subheader("📌 Primary Risk Flags Identified:")
            ml_reject_reasons = []
            ml_tips = []
            if cibil_score < 650:
                ml_reject_reasons.append(f"⚠️ **Low CIBIL Score ({cibil_score})** — maps to a high-risk credit grade ({loan_grade}) and indicates elevated risk of default.")
                ml_tips.append("📉 Pay all credit cards and loans on time to improve your CIBIL score back above 700.")
            if historical_default == "Yes":
                ml_reject_reasons.append("⚠️ **Historical Default Record on File** — historical defaults dramatically increase recurrence likelihood.")
                ml_tips.append("🛡️ Obtain a clearance certificate to prove old default balances have been completely settled.")
            if loan_int_rate > 15:
                ml_reject_reasons.append(f"⚠️ **Extremely High Interest Rate (APR {loan_int_rate}%)** — represents high debt service stress.")
                ml_tips.append("🤝 Try negotiating a lower principal or search for subsidized/collateralized loan products.")
            if emi_ratio > 0.45:
                ml_reject_reasons.append(f"⚠️ **High EMI-to-Income Ratio ({emi_ratio*100:.1f}%)** — leaves limited margin of safety.")
                ml_tips.append(f"📆 Apply for a longer term to stretch the principal out and reduce EMIs below 30% of income.")
            if not ml_reject_reasons:
                ml_reject_reasons.append("⚠️ The combination of variables indicates credit risk exceeding acceptable lender thresholds.")
                ml_tips.append("Reduce your loan size request or increase annual verifiable income.")
            for r in ml_reject_reasons:
                st.markdown(f"- {r}")
            st.markdown("---")
            st.subheader("📌 Recommended Corrective Actions:")
            for tip in ml_tips:
                st.markdown(f"- {tip}")

        # ── SHAP Explanation ─────────────────────
        if hide_shap:
            st.stop()

        st.markdown("---")
        st.subheader("🔍 Explainable AI (SHAP Feature Contribution)")

        feature_labels = {
            'customer_age':         'Applicant Age',
            'customer_income':      'Annual Income',
            'home_ownership':       'Home Ownership Status',
            'employment_duration': 'Employment Experience (Years)',
            'loan_intent':          'Loan Purpose',
            'loan_grade':           'CIBIL Score (Grade)',
            'loan_amnt':            'Loan Amount Requested',
            'loan_int_rate':        'Interest Rate (APR)',
            'term_years':           'Loan Term (Years)',
            'historical_default':   'Historical Default Flag',
            'cred_hist_length':     'Credit History Duration (Years)',
            'loan_to_income':       'Loan-to-Income (LTI) Ratio',
            'emi_to_income':        'Debt-to-Income (FOIR / EMI) Ratio'
        }

        with st.spinner("Generating SHAP feature attributions..."):
            try:
                explainer   = shap.TreeExplainer(shap_model)
                shap_values = explainer(encoded_df)
                sv = shap_values[:, :, 1] if len(shap_values.values.shape) == 3 else shap_values

                raw_vals  = sv[0].values
                feat_names = [feature_labels.get(f, f) for f in encoded_df.columns]

                # Sort by absolute impact
                sorted_idx = np.argsort(np.abs(raw_vals))[::-1]
                sorted_vals  = raw_vals[sorted_idx]
                sorted_names = [feat_names[i] for i in sorted_idx]

                # Summary table
                st.markdown("#### 📋 Feature Impact Matrix")
                table_rows = []
                for name, val in zip(sorted_names, sorted_vals):
                    if val > 0.02:
                        direction = "🔴 Pushes Towards Rejection"
                        strength  = "High" if abs(val) > 0.2 else "Moderate" if abs(val) > 0.05 else "Low"
                    elif val < -0.02:
                        direction = "🟢 Supports Approval"
                        strength  = "High" if abs(val) > 0.2 else "Moderate" if abs(val) > 0.05 else "Low"
                    else:
                        direction = "⚪ Neutral"
                        strength  = "Negligible"
                    table_rows.append({"Variable": name, "Influence": direction, "Strength": strength})

                st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

                # Contribution Bar Chart (Stunning Dark Matte Theme)
                st.markdown("#### 📊 Contribution Chart")
                colors = ["#ec4899" if v > 0 else "#10b981" for v in sorted_vals] # Neon Pink and Neon Emerald
                fig_bar, ax_bar = plt.subplots(figsize=(9, 4.5))
                ax_bar.barh(sorted_names[::-1], sorted_vals[::-1], color=colors[::-1], edgecolor='none', height=0.6)
                ax_bar.axvline(0, color=(1.0, 1.0, 1.0, 0.2), linewidth=1.0, linestyle='--')
                ax_bar.set_xlabel("Contribution Value (+ = Rejection risk  |  − = Approval support)", fontsize=9, color='#cbd5e1')
                ax_bar.set_title("Individual Feature Impact Attribution", fontsize=10, fontweight='bold', color='#f1f5f9')
                
                # Dark Mode Styles for Bar Chart
                fig_bar.patch.set_facecolor('#0d1326')
                ax_bar.set_facecolor('#0d1326')
                ax_bar.xaxis.label.set_color('#cbd5e1')
                ax_bar.yaxis.label.set_color('#cbd5e1')
                ax_bar.tick_params(colors='#cbd5e1', which='both', labelsize=9)
                ax_bar.spines['top'].set_visible(False)
                ax_bar.spines['right'].set_visible(False)
                ax_bar.spines['left'].set_color((1.0, 1.0, 1.0, 0.1))
                ax_bar.spines['bottom'].set_color((1.0, 1.0, 1.0, 0.1))
                
                plt.tight_layout()
                st.pyplot(fig_bar, clear_figure=True)

                # Detailed Waterfall Chart (Stunning Dark Matte Theme)
                with st.expander("🔬 View Advanced SHAP Waterfall Chart"):
                    sv[0].feature_names = feat_names
                    fig_wf = plt.figure(figsize=(10, 5))
                    shap.plots.waterfall(sv[0], show=False)
                    
                    # Dark Mode Styles for Waterfall Chart
                    fig_wf.patch.set_facecolor('#0d1326')
                    ax_wf = plt.gca()
                    ax_wf.set_facecolor('#0d1326')
                    ax_wf.xaxis.label.set_color('#cbd5e1')
                    ax_wf.yaxis.label.set_color('#cbd5e1')
                    ax_wf.tick_params(colors='#cbd5e1', which='both', labelsize=9)
                    
                    # Update text colors in SHAP plot to work in dark mode
                    for text in ax_wf.texts:
                        text.set_color('#cbd5e1')
                        
                    plt.tight_layout()
                    st.pyplot(fig_wf, clear_figure=True)

            except Exception as e:
                st.warning(f"Could not generate SHAP explanation: {e}")

# Footer / Copyright Notice
st.markdown("""
    <div style="text-align: center; margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid rgba(255, 255, 255, 0.08); font-size: 0.85rem; color: #64748b;">
        © 2026 maheshbhurake2003. All rights reserved.
    </div>
""", unsafe_allow_html=True)
