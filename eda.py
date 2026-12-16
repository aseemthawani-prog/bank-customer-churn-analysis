import pandas as pd

# 1. Load dataset
df = pd.read_csv("data/European_Bank.csv")

print("=== SHAPE (Rows, Columns) ===")
print(df.shape)

print("\n=== COLUMNS & DATA TYPES ===")
print(df.dtypes)

print("\n=== FIRST 5 ROWS ===")
print(df.head())

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

print("\n=== DUPLICATE ROWS ===")
print(df.duplicated().sum())

print("\n=== TARGET DISTRIBUTION (Exited) ===")
print(df["Exited"].value_counts())
print("\nChurn Rate (%):")
print((df["Exited"].value_counts(normalize=True) * 100).round(2))

print("\n=== NUMERICAL SUMMARY ===")
print(df.describe().round(2))

print("\n=== CHURN RATE BY GEOGRAPHY ===")
print((df.groupby("Geography")["Exited"].mean() * 100).round(2))

print("\n=== CHURN RATE BY GENDER ===")
print((df.groupby("Gender")["Exited"].mean() * 100).round(2))

print("\n=== CHURN RATE BY IS_ACTIVE_MEMBER ===")
print((df.groupby("IsActiveMember")["Exited"].mean() * 100).round(2))

print("\n=== CHURN RATE BY NUM_OF_PRODUCTS ===")
print((df.groupby("NumOfProducts")["Exited"].mean() * 100).round(2))