from pathlib import Path
import numpy as np
import pandas as pd

# Note: The project directory itself is named "UCI_Credit_Card.csv"
PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
RAW_PATH = PROJECT_DIR / "UCI_Credit_Card.csv"
OUT_PATH = PROJECT_DIR / "UCI_Credit_Card_clean.csv"

df = pd.read_csv(RAW_PATH)

if "PAY_1" in df.columns and "PAY_0" not in df.columns:
  df = df.rename(columns={"PAY_1": "PAY_0"})

bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
pay_status_cols = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

print("=== Exact Min / Max for Key Numeric Columns ===")
print(
    df[["LIMIT_BAL", "AGE"] + pay_status_cols + bill_cols + pay_amt_cols]
    .agg(["min", "max"])
    .T
)

print("\nDuplicate rows count:", int(df.duplicated().sum()))
print("Missing values count:", int(df.isnull().sum().sum()))
print(
    "Negative BILL_AMT counts:",
    {c: int((df[c] < 0).sum()) for c in bill_cols},
)

df_clean = df.copy()

# Consolidate undocumented category codes (0, 5, 6 -> 4 for EDUCATION; 0 -> 3 for MARRIAGE)
df_clean["EDUCATION_CLEAN"] = df_clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
df_clean["MARRIAGE_CLEAN"] = df_clean["MARRIAGE"].replace({0: 3})

sex_map = {1: "Male", 2: "Female"}
edu_map = {
    1: "Graduate School",
    2: "University",
    3: "High School",
    4: "Others/Unknown",
}
mar_map = {1: "Married", 2: "Single", 3: "Others/Unknown"}

df_clean["SEX_LABEL"] = df_clean["SEX"].map(sex_map)
df_clean["EDUCATION_LABEL"] = df_clean["EDUCATION_CLEAN"].map(edu_map)
df_clean["MARRIAGE_LABEL"] = df_clean["MARRIAGE_CLEAN"].map(mar_map)

# 6-month aggregates & behavioral ratios
df_clean["TOTAL_BILL_6M"] = df_clean[bill_cols].sum(axis=1)
df_clean["TOTAL_PAY_6M"] = df_clean[pay_amt_cols].sum(axis=1)
df_clean["AVG_BILL_6M"] = df_clean[bill_cols].mean(axis=1)
df_clean["AVG_PAY_6M"] = df_clean[pay_amt_cols].mean(axis=1)

df_clean["UTILIZATION_LATEST"] = np.where(
    df_clean["LIMIT_BAL"] > 0,
    df_clean["BILL_AMT1"].clip(lower=0.0) / df_clean["LIMIT_BAL"],
    0.0,
)

df_clean["PAY_TO_BILL_RATIO_6M"] = np.where(
    df_clean["TOTAL_BILL_6M"] > 0,
    (df_clean["TOTAL_PAY_6M"] / df_clean["TOTAL_BILL_6M"]).clip(
        lower=0.0, upper=5.0
    ),
    0.0,
)

df_clean["DELAYED_MONTHS_COUNT"] = (df_clean[pay_status_cols] >= 1).sum(axis=1)
df_clean["MAX_DELAY_MONTHS"] = df_clean[pay_status_cols].max(axis=1)

# Signed log transform for skewed monetary variables (handles negative values safely)
slog_targets = ["LIMIT_BAL"] + bill_cols + pay_amt_cols + ["TOTAL_PAY_6M"]
for col in slog_targets:
  df_clean[f"SLOG_{col}"] = np.sign(df_clean[col]) * np.log1p(
      np.abs(df_clean[col])
  )

df_clean.to_csv(OUT_PATH, index=False)
print(f"\nSaved cleaned dataset to: {OUT_PATH}")
print("Cleaned shape:", df_clean.shape)
