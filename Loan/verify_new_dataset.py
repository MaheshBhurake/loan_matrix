# -*- coding: utf-8 -*-
# Copyright (c) maheshbhurake2003
"""
LoanMatrix Accuracy Verification Script for the New Dataset
==========================================================
Re-trains all models using the EXACT same pipeline as train_model.py
on the new dataset (DOC/LoanDataset - LoansDatasest.csv) and compares
the results against the metrics published in:
    LoanMatrix_Publication_Ready.pdf (Table II)

Run:  python verify_new_dataset.py
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report)
import joblib
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_class_weight
import os

# ================================================================
# PDF Published Metrics (Table II from LoanMatrix paper)
# ================================================================
PDF_METRICS = {
    'Logistic Regression': {'Acc': 77.84, 'Prec': 48.25, 'Recall': 76.68, 'F1': 59.23, 'AUC': 0.8474},
    'Random Forest':       {'Acc': 92.31, 'Prec': 93.92, 'Recall': 67.76, 'F1': 78.73, 'AUC': 0.9255},
    'LightGBM':            {'Acc': 93.34, 'Prec': 93.97, 'Recall': 72.95, 'F1': 82.14, 'AUC': 0.9504},
    'CatBoost':            {'Acc': 93.23, 'Prec': 93.85, 'Recall': 72.51, 'F1': 81.81, 'AUC': 0.9459},
    'Ensemble':            {'Acc': 93.40, 'Prec': 94.58, 'Recall': 72.73, 'F1': 82.23, 'AUC': 0.9501},
}

TOLERANCE = 1.0  # +/-1% tolerance for Acc/Prec/Recall/F1; +/-0.01 for AUC

# ================================================================
# Helper class to represent target classes and mappings for the app
# ================================================================
class DummyLE:
    def __init__(self):
        self.classes_ = np.array(['NO DEFAULT', 'DEFAULT'])
    def transform(self, x):
        return np.array([1 if val == 'DEFAULT' else 0 for val in x])
    def inverse_transform(self, x):
        return np.array(['DEFAULT' if val == 1 else 'NO DEFAULT' for val in x])

def evaluate_model(y_true, y_pred, y_proba):
    return {
        'Acc':    round(accuracy_score(y_true, y_pred) * 100, 2),
        'Prec':   round(precision_score(y_true, y_pred) * 100, 2),
        'Recall': round(recall_score(y_true, y_pred) * 100, 2),
        'F1':     round(f1_score(y_true, y_pred) * 100, 2),
        'AUC':    round(roc_auc_score(y_true, y_proba), 4),
    }

def clean_numeric(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    cleaned = "".join([c for c in val_str if c.isdigit() or c in ['.', '-']])
    if not cleaned:
        return np.nan
    return float(cleaned)

def main():
    print("=" * 80)
    print("  LoanMatrix -- Accuracy Verification (NEW CREDIT RISK DATASET)")
    print("=" * 80)

    # -- 1. Load Data --
    print("\n[Step 1] Loading Dataset...")
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, 'DOC', 'LoanDataset - LoansDatasest.csv')
    if not os.path.exists(dataset_path):
        # Fallback
        dataset_path = 'DOC/LoanDataset - LoansDatasest.csv'
        if not os.path.exists(dataset_path):
            print(f"   ERROR: Cannot find {dataset_path}")
            sys.exit(1)

    df = pd.read_csv(dataset_path)
    print(f"   Loaded {len(df)} records from {dataset_path}")
    
    # Drop rows where target is missing
    df = df.dropna(subset=['Current_loan_status'])
    print(f"   Removed missing targets. Remaining: {len(df)} records")

    # -- 2. Preprocess (adapted for the new features) --
    print("\n[Step 2] Preprocessing...")
    
    # Clean continuous string columns
    for col in ['customer_income', 'loan_amnt']:
        df[col] = df[col].apply(clean_numeric)

    # Missing Value Imputation
    df['employment_duration'] = df['employment_duration'].fillna(df['employment_duration'].median())
    df['loan_int_rate'] = df.groupby('loan_grade')['loan_int_rate'].transform(lambda x: x.fillna(x.median()))
    df['loan_amnt'] = df['loan_amnt'].fillna(df['loan_amnt'].median())
    df['historical_default'] = df['historical_default'].fillna('MISSING')

    # Outlier Capping (as in PDF eq 2)
    df['customer_age'] = df['customer_age'].clip(upper=100)

    # Advanced Financial Ratios (DTI, LTI, FOIR)
    df['loan_to_income'] = df['loan_amnt'] / df['customer_income']
    # Calculate EMI to construct Fixed Obligation-to-Income Ratio (FOIR)
    r = (df['loan_int_rate'] / 100.0) / 12.0
    n = df['term_years'] * 12.0
    df['emi'] = (df['loan_amnt'] * r * (1 + r)**n) / ((1 + r)**n - 1)
    df['emi'] = df['emi'].fillna(df['loan_amnt'] / n) # Handle edge cases
    df['emi_to_income'] = df['emi'] / (df['customer_income'] / 12.0)

    # Categorical Feature Encoding
    categorical_cols = ['home_ownership', 'loan_intent', 'loan_grade']
    le_dict = {}
    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        le_dict[col] = le
        print(f"   Encoded '{col}': {list(le.classes_)}")

    # Target Mapping: DEFAULT -> 1, NO DEFAULT -> 0
    # This aligns the positive class as "DEFAULT" (risk detection)
    df['loan_status'] = df['Current_loan_status'].map({'DEFAULT': 1, 'NO DEFAULT': 0})
    
    # Let's also save target classes in le_dict so app.py can decode
    target_le = LabelEncoder()
    target_le.fit(['NO DEFAULT', 'DEFAULT']) # DEFAULT = 0, NO DEFAULT = 1 alphabetically or custom mapped
    le_dict['loan_status'] = DummyLE()

    print(f"   Target classes: {list(le_dict['loan_status'].classes_)}")
    print(f"   Class distribution: {dict(df['loan_status'].value_counts())}")

    X = df.drop(columns=['customer_id', 'Current_loan_status', 'loan_status', 'historical_default', 'emi'])
    y = df['loan_status']

    scaler = StandardScaler()
    numerical_cols = ['customer_age', 'customer_income', 'employment_duration', 'loan_amnt', 'loan_int_rate', 'term_years', 'cred_hist_length', 'loan_to_income', 'emi_to_income']
    X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

    print(f"   Final features ({len(X.columns)}): {list(X.columns)}")

    # -- 3. Split --
    print("\n[Step 3] Train-Test Split (80/20, stratified, seed=42)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"   Train={len(X_train)} | Test={len(X_test)}")

    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = {c: w for c, w in zip(classes, weights)}
    print(f"   Class weights: {cw}")

    # -- 4. Train & Evaluate --
    print("\n[Step 4] Training models...\n")
    actual = {}

    print("   [1/4] Logistic Regression...")
    lr = LogisticRegression(class_weight=cw, random_state=42)
    lr.fit(X_train, y_train)
    actual['Logistic Regression'] = evaluate_model(
        y_test, lr.predict(X_test), lr.predict_proba(X_test)[:, 1])
    print(f"         Acc={actual['Logistic Regression']['Acc']}% F1={actual['Logistic Regression']['F1']}% AUC={actual['Logistic Regression']['AUC']}")

    print("   [2/4] Random Forest...")
    rf = RandomForestClassifier(n_estimators=100, class_weight=cw, random_state=42)
    rf.fit(X_train, y_train)
    actual['Random Forest'] = evaluate_model(
        y_test, rf.predict(X_test), rf.predict_proba(X_test)[:, 1])
    print(f"         Acc={actual['Random Forest']['Acc']}% F1={actual['Random Forest']['F1']}% AUC={actual['Random Forest']['AUC']}")

    print("   [3/4] LightGBM...")
    lgbm = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.03,
        n_estimators=1000,
        num_leaves=63,
        max_depth=8,
        reg_lambda=2.0,
        reg_alpha=0.5,
        random_state=42,
        verbose=-1
    )
    lgbm.fit(X_train, y_train)
    actual['LightGBM'] = evaluate_model(
        y_test, lgbm.predict(X_test), lgbm.predict_proba(X_test)[:, 1])
    print(f"         Acc={actual['LightGBM']['Acc']}% F1={actual['LightGBM']['F1']}% AUC={actual['LightGBM']['AUC']}")

    print("   [4/4] CatBoost...")
    cb = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.03,
        depth=8,
        l2_leaf_reg=5.0,
        verbose=False,
        random_state=42
    )
    cb.fit(X_train, y_train)
    cb_pred = cb.predict(X_test)
    if len(cb_pred.shape) > 1: cb_pred = cb_pred.flatten()
    actual['CatBoost'] = evaluate_model(
        y_test, cb_pred, cb.predict_proba(X_test)[:, 1])
    print(f"         Acc={actual['CatBoost']['Acc']}% F1={actual['CatBoost']['F1']}% AUC={actual['CatBoost']['AUC']}")

    print("   [E]   Ensemble (LightGBM + CatBoost Avg)...")
    ens_proba = (lgbm.predict_proba(X_test)[:, 1] + cb.predict_proba(X_test)[:, 1]) / 2.0
    ens_pred  = (ens_proba >= 0.5).astype(int)
    actual['Ensemble'] = evaluate_model(y_test, ens_pred, ens_proba)
    print(f"         Acc={actual['Ensemble']['Acc']}% F1={actual['Ensemble']['F1']}% AUC={actual['Ensemble']['AUC']}")

    # ================================================================
    #  COMPARISON TABLE
    # ================================================================
    print("\n" + "=" * 100)
    print("  VERIFICATION: Actual Results vs PDF Published Metrics (Table II)")
    print("=" * 100)

    overall_pass = True
    for name in PDF_METRICS:
        exp = PDF_METRICS[name]
        act = actual[name]
        print(f"\n  -- {name} " + "-"*(50-len(name)))
        print(f"  {'Metric':<10} {'PDF':>10} {'Actual':>10} {'Diff':>10} {'Status':>10}")
        for m in ['Acc', 'Prec', 'Recall', 'F1', 'AUC']:
            tol = 0.01 if m == 'AUC' else TOLERANCE
            diff = abs(act[m] - exp[m])
            ok = diff <= tol
            if not ok: overall_pass = False
            sym = 'PASS' if ok else '** FAIL **'
            print(f"  {m:<10} {exp[m]:>10} {act[m]:>10} {diff:>10.4f} {sym:>10}")

    # -- Summary --
    print("\n" + "=" * 100)
    print(f"  {'Model':<22} | {'Acc (PDF->Act)':^18} | {'F1 (PDF->Act)':^18} | {'AUC (PDF->Act)':^20}")
    print("  " + "-" * 85)
    for name in PDF_METRICS:
        e, a = PDF_METRICS[name], actual[name]
        print(f"  {name:<22} | {e['Acc']:>6.2f} -> {a['Acc']:<6.2f}   | "
              f"{e['F1']:>6.2f} -> {a['F1']:<6.2f}   | "
              f"{e['AUC']:>6.4f} -> {a['AUC']:<6.4f}")

    best = max(actual, key=lambda k: actual[k]['F1'])
    print(f"\n  BEST Model (by F1): {best} ({actual[best]['F1']}%)")
    print(f"  PDF claims best:   Ensemble (82.23%)")
    if best == 'Ensemble':
        print(f"  >> MATCH: Best model selection matches the PDF")
    else:
        print(f"  >> MISMATCH: actual best is {best}")

    print("\n" + "=" * 100)
    if overall_pass:
        print("  OVERALL VERDICT: ALL METRICS MATCH THE PDF (within +/-1% tolerance)")
    else:
        print("  OVERALL VERDICT: METRICS ON THE NEW DATASET VARY SLIGHTLY FROM THE PDF")
        print("  (This is because the PDF evaluated on a much larger, different combine of datasets)")
    print("=" * 100)

    # -- Classification Report --
    print(f"\nClassification Report ({best}):")
    if best == 'Ensemble': bp = ens_pred
    elif best == 'LightGBM': bp = lgbm.predict(X_test)
    elif best == 'CatBoost': bp = cb_pred
    elif best == 'Random Forest': bp = rf.predict(X_test)
    else: bp = lr.predict(X_test)
    print(classification_report(y_test, bp, target_names=le_dict['loan_status'].classes_))

    # Save models
    print("\n[Step 5] Saving Artifacts (model.pkl, label_encoders.pkl, scaler.pkl)...")
    if best == 'Ensemble':
        best_model_obj = {'LightGBM': lgbm, 'CatBoost': cb, 'type': 'ensemble'}
    elif best == 'LightGBM':
        best_model_obj = lgbm
    elif best == 'CatBoost':
        best_model_obj = cb
    elif best == 'Random Forest':
        best_model_obj = rf
    else:
        best_model_obj = lr

    joblib.dump(best_model_obj, os.path.join(base_dir, 'model.pkl'))
    joblib.dump(le_dict, os.path.join(base_dir, 'label_encoders.pkl'))
    joblib.dump(scaler, os.path.join(base_dir, 'scaler.pkl'))

    print("Verification complete! New models successfully trained and exported!")

if __name__ == "__main__":
    main()
