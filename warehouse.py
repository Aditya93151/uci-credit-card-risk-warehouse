from pathlib import Path
import sqlite3
import pandas as pd

PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
CLEAN_CSV = PROJECT_DIR / "UCI_Credit_Card_clean.csv"
DB_PATH = PROJECT_DIR / "credit_warehouse.db"
MARTS_DIR = PROJECT_DIR / "data_marts"
MARTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(CLEAN_CSV)

age_bins = [20, 29, 39, 49, 59, 100]
age_labels = ["21-29", "30-39", "40-49", "50-59", "60+"]

dim_client = pd.DataFrame({
    "client_key": df["ID"],
    "sex_code": df["SEX"],
    "sex_label": df["SEX_LABEL"],
    "education_code": df["EDUCATION_CLEAN"],
    "education_label": df["EDUCATION_LABEL"],
    "marriage_code": df["MARRIAGE_CLEAN"],
    "marriage_label": df["MARRIAGE_LABEL"],
    "age": df["AGE"],
    "age_group": pd.cut(
        df["AGE"], bins=age_bins, labels=age_labels, right=True
    ).astype(str),
    "limit_bal": df["LIMIT_BAL"],
})

period_map = [
    (1, "Cycle 1 (Latest)", "BILL_AMT1", "PAY_AMT1", "PAY_0"),
    (2, "Cycle 2", "BILL_AMT2", "PAY_AMT2", "PAY_2"),
    (3, "Cycle 3", "BILL_AMT3", "PAY_AMT3", "PAY_3"),
    (4, "Cycle 4", "BILL_AMT4", "PAY_AMT4", "PAY_4"),
    (5, "Cycle 5", "BILL_AMT5", "PAY_AMT5", "PAY_5"),
    (6, "Cycle 6 (Earliest)", "BILL_AMT6", "PAY_AMT6", "PAY_6"),
]
dim_billing_period = pd.DataFrame(
    period_map,
    columns=[
        "period_key",
        "cycle_label",
        "bill_col",
        "pay_amt_col",
        "pay_status_col",
    ],
)


def classify_status(code: int) -> tuple[str, int]:
  if code == -2:
    return ("No Consumption / Inactive", 0)
  if code == -1:
    return ("Paid Duly (On Time)", 0)
  if code == 0:
    return ("Revolving / Partial / Min Paid", 0)
  return (f"Delinquent ({code} mo)", 1)


status_codes = sorted(
    set(
        pd.concat(
            [df[p_col] for _, _, _, _, p_col in period_map], ignore_index=True
        ).unique()
    )
)
dim_repayment_status = pd.DataFrame(
    [(int(c), *classify_status(int(c))) for c in status_codes],
    columns=["status_code", "status_category", "is_delinquent"],
)

fact_frames = []
for p_key, _, b_col, amt_col, st_col in period_map:
  sub = pd.DataFrame({
      "client_key": df["ID"],
      "period_key": p_key,
      "status_code": df[st_col].astype(int),
      "bill_amt": df[b_col],
      "pay_amt": df[amt_col],
      "default_next_month": df["default.payment.next.month"].astype(int),
  })
  sub["net_balance_after_pay"] = sub["bill_amt"] - sub["pay_amt"]
  fact_frames.append(sub)

fact_monthly_billing = pd.concat(fact_frames, ignore_index=True)

with sqlite3.connect(DB_PATH) as conn:
  dim_client.to_sql("dim_client", conn, if_exists="replace", index=False)
  dim_billing_period.to_sql(
      "dim_billing_period", conn, if_exists="replace", index=False
  )
  dim_repayment_status.to_sql(
      "dim_repayment_status", conn, if_exists="replace", index=False
  )
  fact_monthly_billing.to_sql(
      "fact_monthly_billing", conn, if_exists="replace", index=False
  )

  conn.execute("DROP VIEW IF EXISTS mart_credit_risk_client;")
  conn.execute("""
        CREATE VIEW mart_credit_risk_client AS
        SELECT
            c.client_key,
            c.sex_label,
            c.education_label,
            c.marriage_label,
            c.age,
            c.age_group,
            c.limit_bal,
            SUM(f.bill_amt) AS total_bill_6m,
            SUM(f.pay_amt) AS total_pay_6m,
            AVG(f.bill_amt) AS avg_bill_6m,
            AVG(f.pay_amt) AS avg_pay_6m,
            MAX(CASE WHEN f.period_key = 1 THEN f.bill_amt END) AS latest_bill_amt,
            MAX(CASE WHEN f.period_key = 1 THEN f.pay_amt END) AS latest_pay_amt,
            MAX(CASE WHEN f.period_key = 1 THEN f.status_code END) AS latest_status_code,
            SUM(r.is_delinquent) AS delayed_months_count,
            MAX(f.status_code) AS max_status_code,
            MAX(f.default_next_month) AS default_next_month
        FROM fact_monthly_billing f
        JOIN dim_client c ON f.client_key = c.client_key
        JOIN dim_repayment_status r ON f.status_code = r.status_code
        GROUP BY
            c.client_key, c.sex_label, c.education_label, c.marriage_label,
            c.age, c.age_group, c.limit_bal;
    """)

  conn.execute("DROP VIEW IF EXISTS mart_monthly_cashflow;")
  conn.execute("""
        CREATE VIEW mart_monthly_cashflow AS
        SELECT
            f.client_key,
            c.sex_label,
            c.education_label,
            c.marriage_label,
            c.age_group,
            c.limit_bal,
            p.period_key,
            p.cycle_label,
            r.status_code,
            r.status_category,
            r.is_delinquent,
            f.bill_amt,
            f.pay_amt,
            f.net_balance_after_pay,
            f.default_next_month
        FROM fact_monthly_billing f
        JOIN dim_client c ON f.client_key = c.client_key
        JOIN dim_billing_period p ON f.period_key = p.period_key
        JOIN dim_repayment_status r ON f.status_code = r.status_code;
    """)

  mart_risk_df = pd.read_sql("SELECT * FROM mart_credit_risk_client", conn)
  mart_cashflow_df = pd.read_sql("SELECT * FROM mart_monthly_cashflow", conn)

mart_risk_df.to_csv(MARTS_DIR / "mart_credit_risk_client.csv", index=False)
mart_cashflow_df.to_csv(MARTS_DIR / "mart_monthly_cashflow.csv", index=False)

print("Warehouse created at:", DB_PATH)
print("dim_client shape:", dim_client.shape)
print("dim_billing_period shape:", dim_billing_period.shape)
print("dim_repayment_status shape:", dim_repayment_status.shape)
print("fact_monthly_billing shape:", fact_monthly_billing.shape)
print("mart_credit_risk_client shape:", mart_risk_df.shape)
print("mart_monthly_cashflow shape:", mart_cashflow_df.shape)
