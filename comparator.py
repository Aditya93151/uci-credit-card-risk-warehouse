from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

DATA_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = DATA_DIR / "data_marts" / "mart_credit_risk_client.csv"
CLEAN_PATH = DATA_DIR / "UCI_Credit_Card_clean.csv"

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

models = {
    "Logistic Regression (Balanced Baseline)": Pipeline([
        ("scaler", StandardScaler()),
        (
            "clf",
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
        ),
    ]),
    "Decision Tree (max_depth=6, Balanced)": DecisionTreeClassifier(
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

results = []
plt.figure(figsize=(8, 6))

for name, model in models.items():
  model.fit(X_train, y_train)
  y_prob = model.predict_proba(X_test)[:, 1]
  y_pred = model.predict(X_test)

  auc = roc_auc_score(y_test, y_prob)
  prec = precision_score(y_test, y_pred)
  rec = recall_score(y_test, y_pred)
  f1 = f1_score(y_test, y_pred)

  results.append({
      "Model": name,
      "ROC_AUC": round(auc, 4),
      "Precision": round(prec, 4),
      "Recall": round(rec, 4),
      "F1_Score": round(f1, 4),
  })

  fpr, tpr, _ = roc_curve(y_test, y_prob)
  plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

results_df = pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False)
print("=== Classifier Benchmark vs. Baseline ===")
print(results_df.to_string(index=False))

results_df.to_csv(DATA_DIR / "classifier_benchmark.csv", index=False)

plt.plot([0, 1], [0, 1], "k--", alpha=0.6)
plt.title("ROC Curve Comparison — Default Next Month")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right", fontsize=8.5)
plt.tight_layout()
plt.show()
