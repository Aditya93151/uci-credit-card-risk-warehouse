from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = DATA_DIR / "data_marts" / "mart_credit_risk_client.csv"

df = pd.read_csv(MART_PATH)

# Encode categorical dimensions cleanly for a linear baseline
cat_cols = ["sex_label", "education_label", "marriage_label", "age_group"]
num_cols = [
    "limit_bal",
    "age",
    "total_bill_6m",
    "total_pay_6m",
    "avg_bill_6m",
    "avg_pay_6m",
    "latest_bill_amt",
    "latest_pay_amt",
    "latest_status_code",
    "delayed_months_count",
    "max_status_code",
]

X_raw = pd.concat(
    [df[num_cols], pd.get_dummies(df[cat_cols], drop_first=True)], axis=1
)
y = df["default_next_month"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

# Baseline 1: Standard Logistic Regression
clf_base = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000, random_state=42)),
])
clf_base.fit(X_train, y_train)

y_proba_base = clf_base.predict_proba(X_test)[:, 1]
y_pred_base = clf_base.predict(X_test)

# Baseline 2: Class-weighted Logistic Regression (helps with ~22% minority default class)
clf_bal = Pipeline([
    ("scaler", StandardScaler()),
    (
        "model",
        LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
    ),
])
clf_bal.fit(X_train, y_train)

y_proba_bal = clf_bal.predict_proba(X_test)[:, 1]
y_pred_bal = clf_bal.predict(X_test)

for name, y_pred, y_prob in [
    ("Logistic Regression (Default Threshold 0.5)", y_pred_base, y_proba_base),
    ("Logistic Regression (class_weight='balanced')", y_pred_bal, y_proba_bal),
]:
  print(f"\n=== {name} ===")
  print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
  print(f"Precision: {precision_score(y_test, y_pred):.4f}")
  print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
  print(f"F1-Score : {f1_score(y_test, y_pred):.4f}")
  print(classification_report(y_test, y_pred, digits=4))

# Plot ROC Curve & Confusion Matrix for balanced baseline
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

fpr_b, tpr_b, _ = roc_curve(y_test, y_proba_base)
fpr_w, tpr_w, _ = roc_curve(y_test, y_proba_bal)

axes[0].plot(
    fpr_b,
    tpr_b,
    label=f"Standard LR (AUC = {roc_auc_score(y_test, y_proba_base):.3f})",
)
axes[0].plot(
    fpr_w,
    tpr_w,
    label=f"Balanced LR (AUC = {roc_auc_score(y_test, y_proba_bal):.3f})",
)
axes[0].plot([0, 1], [0, 1], "k--", alpha=0.6)
axes[0].set_title("ROC Curve — Default Next Month")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend()

cm = confusion_matrix(y_test, y_pred_bal)
ConfusionMatrixDisplay(cm, display_labels=["No Default (0)", "Default (1)"]).plot(
    ax=axes[1], cmap="Blues", colorbar=False
)
axes[1].set_title("Confusion Matrix (Balanced LR)")

plt.tight_layout()
plt.show()
