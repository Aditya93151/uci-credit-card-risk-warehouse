import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# 1. Load dataset (update path to your local CSV/XLS file)
df = pd.read_csv("UCI_Credit_Card.csv")

# Clean column name quirk if needed ('PAY_0' vs 'PAY_1')
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nData types:\n", df.dtypes)
print("\nSummary stats:\n", df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

# Check unexpected category codes
for col in ["SEX", "EDUCATION", "MARRIAGE", "default.payment.next.month"]:
  if col in df.columns:
    print(f"\nValue counts for {col}:\n", df[col].value_counts(dropna=False))

pay_cols = [
    c for c in ["PAY_0", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    if c in df.columns
]
for col in pay_cols:
  print(f"\nValue counts for {col}:\n", df[col].value_counts().sort_index())

sns.set_theme(style="whitegrid")

# 2. Target & Demographic distributions
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
sns.countplot(data=df, x="default.payment.next.month", ax=axes[0, 0])
axes[0, 0].set_title("Target Distribution (Default Next Month)")

sns.countplot(
    data=df, x="EDUCATION", hue="default.payment.next.month", ax=axes[0, 1]
)
axes[0, 1].set_title("Education vs. Default")

sns.countplot(
    data=df, x="MARRIAGE", hue="default.payment.next.month", ax=axes[1, 0]
)
axes[1, 0].set_title("Marriage vs. Default")

sns.histplot(data=df, x="AGE", bins=30, kde=True, ax=axes[1, 1])
axes[1, 1].set_title("Age Distribution")
plt.tight_layout()
plt.show()

# 3. Credit Limit & Age vs. Default
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(
    data=df, x="default.payment.next.month", y="LIMIT_BAL", ax=axes[0]
)
axes[0].set_yscale("log")
axes[0].set_title("Credit Limit (Log Scale) by Default")

sns.boxplot(data=df, x="default.payment.next.month", y="AGE", ax=axes[1])
axes[1].set_title("Age by Default")
plt.tight_layout()
plt.show()

# 4. Repayment status (PAY_*) distributions
if pay_cols:
  fig, axes = plt.subplots(2, 3, figsize=(15, 8))
  for ax, col in zip(axes.flatten(), pay_cols[:6]):
    sns.countplot(data=df, x=col, ax=ax)
    ax.set_title(f"{col} Distribution")
    ax.tick_params(axis="x", rotation=45)
  plt.tight_layout()
  plt.show()

# 5. Bill & Payment amounts correlation & distributions
bill_cols = [f"BILL_AMT{i}" for i in range(1, 7) if f"BILL_AMT{i}" in df.columns]
pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7) if f"PAY_AMT{i}" in df.columns]
num_cols = ["LIMIT_BAL", "AGE"] + pay_cols + bill_cols + pay_amt_cols

plt.figure(figsize=(14, 11))
sns.heatmap(
    df[num_cols].corr(), cmap="coolwarm", center=0, annot=False, linewidths=0.3
)
plt.title("Correlation Heatmap of Numeric & Ordinal Features")
plt.tight_layout()
plt.show()

# Check negative bill amounts
neg_bills = {col: int((df[col] < 0).sum()) for col in bill_cols}
print("\nNegative bill counts:", neg_bills)
