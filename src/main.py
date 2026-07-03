from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

Path("results").mkdir(exist_ok=True)

rng = np.random.default_rng(2026)
n = 300
df = pd.DataFrame({
    "age": rng.normal(35, 10, n),
    "income": rng.lognormal(10, 0.45, n),
    "transactions": rng.poisson(12, n),
    "risk_score": rng.normal(0.45, 0.15, n)
})

# Inject missing values, duplicates, and outliers
df.loc[rng.choice(n, 18, replace=False), "income"] = np.nan
df.loc[rng.choice(n, 10, replace=False), "risk_score"] = np.nan
df = pd.concat([df, df.iloc[:8]], ignore_index=True)
outlier_rows = rng.choice(len(df), 12, replace=False)
df.loc[outlier_rows, "income"] *= 7

missing_report = df.isna().mean().reset_index()
missing_report.columns = ["column", "missing_fraction"]

duplicate_count = df.duplicated().sum()

numeric = df.fillna(df.median(numeric_only=True))
detector = IsolationForest(contamination=0.05, random_state=42)
df["outlier_flag"] = detector.fit_predict(numeric) == -1

summary = pd.DataFrame({
    "metric": ["rows", "columns", "duplicates", "outlier_fraction"],
    "value": [len(df), df.shape[1], duplicate_count, df["outlier_flag"].mean()]
})

missing_report.to_csv("results/missing_report.csv", index=False)
summary.to_csv("results/data_quality_summary.csv", index=False)
df.to_csv("results/profiled_dataset.csv", index=False)

plt.figure(figsize=(7,4))
missing_report.plot(kind="bar", x="column", y="missing_fraction", legend=False)
plt.title("Missing Value Fraction by Column")
plt.ylabel("Missing fraction")
plt.tight_layout()
plt.savefig("results/missing_values.png", dpi=180)
plt.close()

print("Data quality profiling completed.")
print(summary)
