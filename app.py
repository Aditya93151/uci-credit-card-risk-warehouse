from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Default & Risk Analytics", layout="wide"
)

PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = PROJECT_DIR / "data_marts" / "mart_credit_risk_client.csv"
CLEAN_PATH = PROJECT_DIR / "UCI_Credit_Card_clean.csv"
MODEL_PATH = PROJECT_DIR / "best_default_model.joblib"
RULES_PATH = PROJECT_DIR / "apriori_association_rules.csv"


@st.cache_data
def load_mart_data():
  mart = pd.read_csv(MART_PATH)
  clean = pd.read_csv(CLEAN_PATH)[
      ["ID", "UTILIZATION_LATEST", "PAY_TO_BILL_RATIO_6M"]
  ]
  return mart.merge(clean, left_on="client_key", right_on="ID", how="inner")


@st.cache_resource
def load_model_artifact():
  return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


df = load_mart_data()
artifact = load_model_artifact()

st.title("UCI Credit Card Risk Warehouse & ML Dashboard")
st.caption(
    "Local pipeline: EDA -> Preprocessing -> Star Schema & Data Marts ->"
    " Regression & Classification -> Apriori -> Deployment"
)

tab1, tab2, tab3 = st.tabs(
    ["Data Mart Overview", "Default Risk Predictor", "Apriori Rules Explorer"]
)

with tab1:
  c1, c2, c3, c4 = st.columns(4)
  c1.metric("Total Clients", f"{len(df):,}")
  c2.metric("Overall Default Rate", f"{df['default_next_month'].mean()*100:.2f}%")
  c3.metric("Median Credit Limit", f"{df['limit_bal'].median():,.0f}")
  c4.metric(
      "Clients w/ Delays (>=1 mo)",
      f"{(df['delayed_months_count'] >= 1).mean()*100:.1f}%",
  )

  delay_summary = (
      df.groupby("delayed_months_count", as_index=False)
      .agg(
          clients=("client_key", "count"),
          default_rate=("default_next_month", "mean"),
          avg_limit=("limit_bal", "mean"),
      )
      .sort_values("delayed_months_count")
  )
  delay_summary["default_rate_pct"] = (
      delay_summary["default_rate"] * 100
  ).round(2)
  st.bar_chart(delay_summary.set_index("delayed_months_count")["default_rate_pct"])
  st.dataframe(delay_summary, width="stretch")

with tab2:
  if artifact is None:
    st.warning("Run `train_and_export.py` first to generate `best_default_model.joblib`.")
  else:
    st.info(
        f"Active Model: **{artifact['model_name']}** (Test ROC-AUC:"
        f" **{artifact['roc_auc']}**)"
    )
    col1, col2, col3 = st.columns(3)
    with col1:
      limit_bal = st.number_input(
          "Credit Limit (LIMIT_BAL)",
          min_value=10000.0,
          max_value=1000000.0,
          value=150000.0,
          step=10000.0,
      )
      age = st.slider("Age", min_value=21, max_value=79, value=34)
      sex_label = st.selectbox("Sex", ["Male", "Female"])
      education_label = st.selectbox(
          "Education",
          ["Graduate School", "University", "High School", "Others/Unknown"],
      )
      marriage_label = st.selectbox(
          "Marital Status", ["Married", "Single", "Others/Unknown"]
      )
    with col2:
      latest_bill_amt = st.number_input(
          "Latest Bill Amount (BILL_AMT1)", value=45000.0, step=5000.0
      )
      latest_pay_amt = st.number_input(
          "Latest Payment Amount (PAY_AMT1)",
          min_value=0.0,
          value=2500.0,
          step=500.0,
      )
      total_bill_6m = st.number_input(
          "6-Month Total Bill", value=240000.0, step=10000.0
      )
      total_pay_6m = st.number_input(
          "6-Month Total Payment", min_value=0.0, value=15000.0, step=2000.0
      )
    with col3:
      latest_status_code = st.selectbox(
          "Latest Repayment Status (PAY_0)",
          options=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
          index=2,
      )
      delayed_months_count = st.slider(
          "Delayed Months Count (6M)", min_value=0, max_value=6, value=0
      )
      max_status_code = st.selectbox(
          "Max Status Code (6M)",
          options=[-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8],
          index=2,
      )

    if st.button("Predict Default Risk", type="primary"):
      age_group = (
          "21-29"
          if age <= 29
          else (
              "30-39"
              if age <= 39
              else ("40-49" if age <= 49 else ("50-59" if age <= 59 else "60+"))
          )
      )
      util_latest = (
          max(latest_bill_amt, 0.0) / limit_bal if limit_bal > 0 else 0.0
      )
      pay_to_bill_6m = (
          np.clip(total_pay_6m / total_bill_6m, 0.0, 5.0)
          if total_bill_6m > 0
          else 0.0
      )

      row_num = pd.DataFrame([{
          "limit_bal": limit_bal,
          "age": age,
          "total_bill_6m": total_bill_6m,
          "total_pay_6m": total_pay_6m,
          "avg_bill_6m": total_bill_6m / 6.0,
          "avg_pay_6m": total_pay_6m / 6.0,
          "latest_bill_amt": latest_bill_amt,
          "latest_pay_amt": latest_pay_amt,
          "latest_status_code": latest_status_code,
          "delayed_months_count": delayed_months_count,
          "max_status_code": max_status_code,
          "UTILIZATION_LATEST": util_latest,
          "PAY_TO_BILL_RATIO_6M": pay_to_bill_6m,
      }])
      row_dummies = pd.get_dummies(
          pd.DataFrame([{
              "sex_label": sex_label,
              "education_label": education_label,
              "marriage_label": marriage_label,
              "age_group": age_group,
          }]),
          drop_first=True,
      )
      X_input = pd.concat([row_num, row_dummies], axis=1).reindex(
          columns=artifact["feature_columns"], fill_value=0
      )
      prob_default = float(artifact["pipeline"].predict_proba(X_input)[0, 1])
      risk_tier = (
          "High Risk"
          if prob_default >= 0.60
          else ("Moderate Risk" if prob_default >= 0.35 else "Low Risk")
      )
      st.metric("Predicted Probability of Default Next Month", f"{prob_default*100:.2f}%")
      st.write(f"**Risk Tier:** {risk_tier}")

with tab3:
  if RULES_PATH.exists():
    rules_df = pd.read_csv(RULES_PATH)
    min_lift = st.slider(
        "Minimum Lift", min_value=1.0, max_value=5.0, value=1.2, step=0.1
    )
    only_default = st.checkbox("Show rules predicting DEFAULT=Yes", value=True)
    filtered = rules_df[rules_df["lift"] >= min_lift].copy()
    if only_default and "consequents" in filtered.columns:
      filtered = filtered[filtered["consequents"].str.contains("DEFAULT=Yes", na=False)]
    st.dataframe(
        filtered.sort_values(by=["lift", "confidence"], ascending=False),
        width="stretch",
    )
  else:
    st.info("Run `apriori.py` first to generate `apriori_association_rules.csv`.")
