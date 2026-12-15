from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_DIR = Path(r"D:\Aditya\MITAOE\SEM V\MDM-DataAnalytics\UCI_Credit_Card.csv")
MART_PATH = PROJECT_DIR / "data_marts" / "mart_credit_risk_client.csv"
CLEAN_PATH = PROJECT_DIR / "UCI_Credit_Card_clean.csv"

mart = pd.read_csv(MART_PATH)
clean = pd.read_csv(CLEAN_PATH)[
    ["ID", "UTILIZATION_LATEST", "PAY_TO_BILL_RATIO_6M"]
]
df = mart.merge(clean, left_on="client_key", right_on="ID", how="inner")

basket_df = pd.DataFrame(index=df.index)
basket_df["SEX"] = "SEX=" + df["sex_label"].astype(str)
basket_df["EDU"] = "EDU=" + df["education_label"].astype(str)
basket_df["MARRIAGE"] = "MARRIAGE=" + df["marriage_label"].astype(str)
basket_df["AGE_GRP"] = "AGE=" + df["age_group"].astype(str)
basket_df["LIMIT_TIER"] = pd.qcut(
    df["limit_bal"],
    q=3,
    labels=["LIMIT=Low", "LIMIT=Mid", "LIMIT=High"],
).astype(str)
basket_df["UTIL_TIER"] = pd.cut(
    df["UTILIZATION_LATEST"],
    bins=[-np.inf, 0.20, 0.70, np.inf],
    labels=["UTIL=Low(<20%)", "UTIL=Mid(20-70%)", "UTIL=High(>70%)"],
).astype(str)
basket_df["DELAY_HISTORY"] = pd.cut(
    df["delayed_months_count"],
    bins=[-1, 0, 1, 6],
    labels=["DELAYS=None(0)", "DELAYS=One(1)", "DELAYS=Multiple(2+)"],
).astype(str)
basket_df["LATEST_STATUS"] = np.select(
    [
        df["latest_status_code"] >= 1,
        df["latest_status_code"] == 0,
        df["latest_status_code"] == -1,
        df["latest_status_code"] == -2,
    ],
    [
        "LATEST=Delinquent",
        "LATEST=Revolving",
        "LATEST=PaidDuly",
        "LATEST=Inactive",
    ],
    default="LATEST=Other",
)
basket_df["DEFAULT"] = np.where(
    df["default_next_month"] == 1, "DEFAULT=Yes", "DEFAULT=No"
)

trans = pd.get_dummies(basket_df, prefix="", prefix_sep="").astype(bool)
min_support = 0.05
max_len = 3

freq_sets = {}
current_items = [
    frozenset([col])
    for col in trans.columns
    if trans[col].mean() >= min_support
]
for itemset in current_items:
  freq_sets[itemset] = float(trans[next(iter(itemset))].mean())

k = 2
while current_items and k <= max_len:
  prev_list = sorted(
      [sorted(list(s))[0] for s in current_items if len(s) == 1]
  )
  candidates = []
  for combo in combinations(prev_list, k):
    c_set = frozenset(combo)
    if all(frozenset(sub) in freq_sets for sub in combinations(combo, k - 1)):
      mask = np.logical_and.reduce([trans[item].to_numpy() for item in combo])
      sup = float(mask.mean())
      if sup >= min_support:
        freq_sets[c_set] = sup
        candidates.append(c_set)
  current_items = candidates
  k += 1

rules_list = []
for itemset, sup_ab in freq_sets.items():
  if len(itemset) < 2:
    continue
  items_sorted = sorted(list(itemset))
  for r in range(1, len(items_sorted)):
    for ant_tuple in combinations(items_sorted, r):
      ant = frozenset(ant_tuple)
      cons = itemset - ant
      sup_a = freq_sets.get(ant)
      sup_b = freq_sets.get(cons)
      if sup_a and sup_b:
        conf = sup_ab / sup_a
        lift = conf / sup_b
        if lift >= 1.2:
          rules_list.append({
              "antecedents": ", ".join(sorted(list(ant))),
              "consequents": ", ".join(sorted(list(cons))),
              "support": round(sup_ab, 4),
              "confidence": round(conf, 4),
              "lift": round(lift, 4),
          })

rules_df = pd.DataFrame(rules_list).sort_values(
    by=["lift", "confidence"], ascending=False
)
print(f"Total rules (lift >= 1.2): {len(rules_df)}")
print("\n=== Top 15 Association Rules ===")
print(rules_df.head(15).to_string(index=False))

default_rules = rules_df[rules_df["consequents"] == "DEFAULT=Yes"].sort_values(
    by=["lift", "confidence"], ascending=False
)
print("\n=== Top Rules Predicting DEFAULT=Yes ===")
print(default_rules.head(15).to_string(index=False))

rules_df.to_csv(PROJECT_DIR / "apriori_association_rules.csv", index=False)
print("\nSaved rules to:", PROJECT_DIR / "apriori_association_rules.csv")
