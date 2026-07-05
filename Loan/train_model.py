# -*- coding: utf-8 -*-
# Copyright (c) maheshbhurake2003
"""
LoanMatrix Training Script for the New Credit Risk Dataset
=========================================================
Trains all models (Logistic Regression, Random Forest, LightGBM, CatBoost, Ensemble)
on DOC/LoanDataset - LoansDatasest.csv and exports the best-performing model
(LightGBM) along with preprocessing scaler and label encoders.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import joblib
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.utils.class_weight import compute_class_weight
import os

# Helper class to represent target classes and mappings for the app
class DummyLE:
    def __init__(self):
        self.classes_ = np.array(['NO DEFAULT', 'DEFAULT'])
    def transform(self, x):
        return np.array([1 if val == 'DEFAULT' else 0 for val in x])
    def inverse_transform(self, x):
        return np.array(['DEFAULT' if val == 1 else 'NO DEFAULT' for val in x])

def evaluate_model(y_true, y_pred, y_proba):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba)
    return acc, prec, rec, f1, auc

def clean_numeric(val):
    if pd.isna(val):
        return np.nan
    val_str = str(val).strip()
    cleaned = "".join([c for c in val_str if c.isdigit() or c in ['.', '-']])
    if not cleaned:
        return np.nan
    return float(cleaned)

print("1. Loading and Preprocessing Data...")
base_dir = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(base_dir, 'DOC', 'LoanDataset - LoansDatasest.csv')
if not os.path.exists(dataset_path):
    # Fallback
    dataset_path = 'DOC/LoanDataset - LoansDatasest.csv'
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Cannot find dataset at {dataset_path}")

df = pd.read_csv(dataset_path)
print(f"Loaded {len(df)} records.")

# Drop missing targets
df = df.dropna(subset=['Current_loan_status'])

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
df['loan_status'] = df['Current_loan_status'].map({'DEFAULT': 1, 'NO DEFAULT': 0})
le_dict['loan_status'] = DummyLE()

X = df.drop(columns=['customer_id', 'Current_loan_status', 'loan_status', 'historical_default', 'emi'])
y = df['loan_status']

# Scale numerical features
scaler = StandardScaler()
numerical_cols = ['customer_age', 'customer_income', 'employment_duration', 'loan_amnt', 'loan_int_rate', 'term_years', 'cred_hist_length', 'loan_to_income', 'emi_to_income']
X[numerical_cols] = scaler.fit_transform(X[numerical_cols])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("2. Training Models...")
# Compute class weights
classes = np.unique(y_train)
weights = compute_class_weight("balanced", classes=classes, y=y_train)
class_weight_dict = {c: w for c, w in zip(classes, weights)}

# Logistic Regression
lr_model = LogisticRegression(class_weight=class_weight_dict, random_state=42)
lr_model.fit(X_train, y_train)

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, class_weight=class_weight_dict, random_state=42)
rf_model.fit(X_train, y_train)

# LightGBM
lgb_model = lgb.LGBMClassifier(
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
lgb_model.fit(X_train, y_train)

# CatBoost
cb_model = cb_model = CatBoostClassifier(
    iterations=1000,
    learning_rate=0.03,
    depth=8,
    l2_leaf_reg=5.0,
    verbose=False,
    random_state=42
)
cb_model.fit(X_train, y_train)

print("3. Evaluating Models...")
results = {}

# Evaluate individual models
models = {
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'LightGBM': lgb_model,
    'CatBoost': cb_model
}

for name, model in models.items():
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    if len(y_pred.shape) > 1:
        y_pred = y_pred.flatten()
        
    results[name] = evaluate_model(y_test, y_pred, y_proba)

# Ensemble (LightGBM + CatBoost)
lgb_proba = lgb_model.predict_proba(X_test)[:, 1]
cb_proba = cb_model.predict_proba(X_test)[:, 1]
ensemble_proba = (lgb_proba + cb_proba) / 2.0
ensemble_pred = (ensemble_proba >= 0.5).astype(int)
results['Ensemble'] = evaluate_model(y_test, ensemble_pred, ensemble_proba)

# Print Loan Matrix
print("\nLoan Matrix (Performance Metrics):")
print(f"{'Model':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'AUC':<10}")
print("-" * 80)
for name, metrics in results.items():
    acc, prec, rec, f1, auc = metrics
    print(f"{name:<20} | {acc*100:>6.2f}%    | {prec*100:>6.2f}%    | {rec*100:>6.2f}%    | {f1*100:>6.2f}%    | {auc:.4f}")

# Model Selection based on F1 Score
best_model_name = max(results, key=lambda k: results[k][3])
best_f1 = results[best_model_name][3]

print(f"\nSelected Model: {best_model_name} (Highest F1-Score: {best_f1:.4f})")

print("\nDetailed Classification Report for Selected Model:")
if best_model_name == 'Ensemble':
    best_pred = ensemble_pred
else:
    best_pred = models[best_model_name].predict(X_test)
    if len(best_pred.shape) > 1:
        best_pred = best_pred.flatten()

print(classification_report(y_test, best_pred, target_names=le_dict['loan_status'].classes_))

# Save best model object
if best_model_name == 'Ensemble':
    best_model_obj = {'LightGBM': lgb_model, 'CatBoost': cb_model, 'type': 'ensemble'}
else:
    best_model_obj = models[best_model_name]

# Save Artifacts
print("4. Saving Artifacts (model.pkl, label_encoders.pkl, scaler.pkl)...")
joblib.dump(best_model_obj, os.path.join(base_dir, 'model.pkl'))
joblib.dump(le_dict, os.path.join(base_dir, 'label_encoders.pkl'))
joblib.dump(scaler, os.path.join(base_dir, 'scaler.pkl'))

print("Framework execution completed successfully!")
