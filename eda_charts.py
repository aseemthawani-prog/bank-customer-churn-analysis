import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

df = pd.read_csv("European_Bank.csv")
sns.set_theme(style="whitegrid")

print("--- Numerical Summary ---")
print(df[["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]].describe().round(2))

print("\n--- Churn Rate by Geography ---")
print((df.groupby("Geography")["Exited"].mean() * 100).round(2))

print("\n--- Churn Rate by Gender ---")
print((df.groupby("Gender")["Exited"].mean() * 100).round(2))

print("\n--- Churn Rate by IsActiveMember (1=Active, 0=Inactive) ---")
print((df.groupby("IsActiveMember")["Exited"].mean() * 100).round(2))

print("\n--- Churn Rate by NumOfProducts ---")
print((df.groupby("NumOfProducts")["Exited"].mean() * 100).round(2))

print("\n--- Average Age & Balance by Exited ---")
print(df.groupby("Exited")[["Age", "Balance", "CreditScore", "EstimatedSalary"]].mean().round(2))

# Chart 1: Churn by Geography & Active Status
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
(df.groupby("Geography")["Exited"].mean() * 100).plot(kind="bar", ax=axes[0], color=["#2563eb", "#16a34a", "#f59e0b"])
axes[0].set_title("Churn Rate (%) by Geography")
axes[0].set_ylabel("Churn Rate (%)")
axes[0].tick_params(axis="x", rotation=0)

(df.groupby("IsActiveMember")["Exited"].mean() * 100).plot(kind="bar", ax=axes[1], color=["#dc2626", "#16a34a"])
axes[1].set_title("Churn Rate (%) by Active Status (0=Inactive, 1=Active)")
axes[1].set_ylabel("Churn Rate (%)")
axes[1].set_xticklabels(["Inactive (0)", "Active (1)"], rotation=0)

plt.tight_layout()
plt.savefig("churn_overview.png", dpi=150)
plt.close()

# Chart 2: Age distribution by Exited
plt.figure(figsize=(8, 4.5))
sns.boxplot(data=df, x="Exited", y="Age", palette=["#16a34a", "#dc2626"])
plt.title("Age Distribution by Churn Status (0=Retained, 1=Churned)")
plt.tight_layout()
plt.savefig("age_vs_churn.png", dpi=150)
plt.close()

print("\nCharts saved: churn_overview.png aur age_vs_churn.png")