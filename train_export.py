from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = PROJECT_DIR / "data_marts" / "mart_credit_risk_client.csv"
CLEAN_PATH = PROJECT_DIR / "UCI_Credit_Card_clean.csv"
MODEL_OUT = PROJECT_DIR / "best_default_model.joblib"

mart = pd.read_csv(MART_PATH)
clean = pd.read_csv(CLEAN_PATH)[
    ["ID", "UTILIZATION_LATEST", "PAY_TO_BILL_RATIO_6M"]
]
df = mart.merge(clean, left_on="client_key", right_on="ID", how="inner")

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
    "UTILIZATION_LATEST",
    "PAY_TO_BILL_RATIO_6M",
]

X = pd.concat(
    [df[num_cols], pd.get_dummies(df[cat_cols], drop_first=True)], axis=1
)
y = df["default_next_month"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

candidates = {
    "Logistic Regression (Balanced)": Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
        ),
    ]),
    "Decision Tree (Balanced)": DecisionTreeClassifier(
        max_depth=6, min_samples_leaf=30, class_weight="balanced", random_state=42
    ),
    "Random Forest (Balanced)": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=6, random_state=42
    ),
}

best_name = None
best_auc = -1.0
best_model = None
rows = []

for name, model in candidates.items():
  model.fit(X_train, y_train)
  prob = model.predict_proba(X_test)[:, 1]
  pred = model.predict(X_test)
  auc = roc_auc_score(y_test, prob)
  prec = precision_score(y_test, pred)
  rec = recall_score(y_test, pred)
  f1 = f1_score(y_test, pred)
  rows.append({
      "Model": name,
      "ROC_AUC": round(auc, 4),
      "Precision": round(prec, 4),
      "Recall": round(rec, 4),
      "F1_Score": round(f1, 4),
  })
  if auc > best_auc:
    best_auc = auc
    best_name = name
    best_model = model

benchmark_df = pd.DataFrame(rows).sort_values(by="ROC_AUC", ascending=False)
print("=== Classifier Benchmark Table ===")
print(benchmark_df.to_string(index=False))
benchmark_df.to_csv(PROJECT_DIR / "classifier_benchmark.csv", index=False)

joblib.dump(
    {
        "model_name": best_name,
        "roc_auc": round(best_auc, 4),
        "pipeline": best_model,
        "feature_columns": X.columns.tolist(),
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    },
    MODEL_OUT,
)
print(f"\nSaved best model ({best_name}, AUC={best_auc:.4f}) to: {MODEL_OUT}")
