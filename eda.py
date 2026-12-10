from pathlib import Path
import pandas as pd

file_path = Path("European_Bank.csv")
df = pd.read_csv(file_path)

print("Rows aur Columns:", df.shape)
print("\nColumns:", list(df.columns))
print("\nPehli 5 rows:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())

if "Exited" in df.columns:
    print("\nExited count:\n", df["Exited"].value_counts())
    print("\nChurn rate (%):", round(df["Exited"].mean() * 100, 2))

if "Year" in df.columns:
    print("\nYear wise counts:\n", df["Year"].value_counts().sort_index())