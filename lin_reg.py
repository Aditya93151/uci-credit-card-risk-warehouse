from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = PROJECT_DIR / "data_marts" / "mart_credit_risk_client.csv"
CLEAN_PATH = PROJECT_DIR / "UCI_Credit_Card_clean.csv"

mart = pd.read_csv(MART_PATH)
clean = pd.read_csv(CLEAN_PATH)[
    ["ID", "SLOG_LIMIT_BAL", "SLOG_BILL_AMT1", "UTILIZATION_LATEST"]
]
df = mart.merge(clean, left_on="client_key", right_on="ID", how="inner")

# Model 1: Raw Simple Linear Regression
X_raw = df[["limit_bal"]]
y_raw = df["latest_bill_amt"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X_raw, y_raw, test_size=0.2, random_state=42
)

reg_raw = LinearRegression()
reg_raw.fit(X_tr, y_tr)
pred_raw = reg_raw.predict(X_te)

print("=== Model 1: Raw Simple Regression (latest_bill_amt ~ limit_bal) ===")
print(f"Intercept (b0): {reg_raw.intercept_:.2f}")
print(f"Slope     (b1): {reg_raw.coef_[0]:.4f}")
print(f"Test R^2      : {r2_score(y_te, pred_raw):.4f}")
print(f"Test MAE      : {mean_absolute_error(y_te, pred_raw):.2f}")
print(f"Test RMSE     : {np.sqrt(mean_squared_error(y_te, pred_raw)):.2f}")

# Model 2: Signed-Log Simple Linear Regression
X_slog = df[["SLOG_LIMIT_BAL"]]
y_slog = df["SLOG_BILL_AMT1"]
Xs_tr, Xs_te, ys_tr, ys_te = train_test_split(
    X_slog, y_slog, test_size=0.2, random_state=42
)

reg_slog = LinearRegression()
reg_slog.fit(Xs_tr, ys_tr)
pred_slog_test = reg_slog.predict(Xs_te)

inv_slog = lambda v: np.sign(v) * np.expm1(np.clip(np.abs(v), 0, 30))
y_te_orig = inv_slog(ys_te)
pred_slog_orig = inv_slog(pred_slog_test)

print(
    "\n=== Model 2: Signed-Log Simple Regression (SLOG_BILL_AMT1 ~"
    " SLOG_LIMIT_BAL) ==="
)
print(f"Signed-Log Test R^2      : {r2_score(ys_te, pred_slog_test):.4f}")
print(f"Back-transformed Test MAE: {mean_absolute_error(y_te_orig, pred_slog_orig):.2f}")
print(
    "Back-transformed Test RMSE:"
    f" {np.sqrt(mean_squared_error(y_te_orig, pred_slog_orig)):.2f}"
)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sample = df.sample(n=3000, random_state=42)
axes[0].scatter(
    sample["limit_bal"], sample["latest_bill_amt"], alpha=0.2, s=12, label="Clients"
)
x_line = np.linspace(df["limit_bal"].min(), df["limit_bal"].max(), 200).reshape(
    -1, 1
)
axes[0].plot(
    x_line,
    reg_raw.predict(x_line),
    color="red",
    linewidth=2,
    label="Linear Fit",
)
axes[0].set_title("Latest Bill vs. Credit Limit (Raw)")
axes[0].set_xlabel("LIMIT_BAL")
axes[0].set_ylabel("BILL_AMT1")
axes[0].legend()

residuals = y_te - pred_raw
axes[1].scatter(pred_raw, residuals, alpha=0.2, s=12)
axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
axes[1].set_title("Residuals vs. Predicted (Raw Linear Regression)")
axes[1].set_xlabel("Predicted BILL_AMT1")
axes[1].set_ylabel("Residual (Actual - Predicted)")
plt.tight_layout()
plt.show()
