import pandas as pd
import numpy as np

df = pd.read_csv("data/European_Bank.csv")

cols_to_drop = [c for c in ["CustomerId", "Surname", "Year"] if c in df.columns]
df_clean = df.drop(columns=cols_to_drop).copy()

num_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df_clean.select_dtypes(exclude=[np.number]).columns.tolist()

for col in num_cols:
    if df_clean[col].isnull().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

for col in cat_cols:
    if df_clean[col].isnull().any():
        df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])

df_clean["BalanceToSalaryRatio"] = df_clean["Balance"] / (df_clean["EstimatedSalary"] + 1e-5)
df_clean["ProductDensity"] = df_clean["NumOfProducts"] / (df_clean["Tenure"] + 1)
df_clean["EngagementProductInteraction"] = df_clean["IsActiveMember"] * df_clean["NumOfProducts"]
df_clean["AgeTenureInteraction"] = df_clean["Age"] * df_clean["Tenure"]

df_encoded = pd.get_dummies(df_clean, columns=["Geography", "Gender"], drop_first=True, dtype=int)

output_path = "data/processed_bank_churn.csv"
df_encoded.to_csv(output_path, index=False)

print("=== PREPROCESSING COMPLETE ===")
print("Saved to:", output_path)
print("Final Shape ^(Rows, Columns^):", df_encoded.shape)
print("\nColumns:")
print(list(df_encoded.columns))
print("\nAny missing values left?:", df_encoded.isnull().sum().sum())
