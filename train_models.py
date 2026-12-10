import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# 1. Load Data
df = pd.read_csv("European_Bank.csv")

# 2. Feature Engineering
df["BalanceToSalary"] = df["Balance"] / (df["EstimatedSalary"] + 1.0)
df["IsZeroBalance"] = (df["Balance"] == 0).astype(int)
df["InactiveHighBalance"] = ((df["IsActiveMember"] == 0) & (df["Balance"] > df["Balance"].median())).astype(int)
df["AgeGroup"] = pd.cut(
    df["Age"],
    bins=[17, 30, 45, 60, 100],
    labels=["18-30", "31-45", "46-60", "60+"]
).astype(str)

# Drop non-predictive ID/text columns (keep Year or drop if constant)
drop_cols = ["CustomerId", "Surname"]
if df["Year"].nunique() <= 1:
    drop_cols.append("Year")

X = df.drop(columns=["Exited"] + drop_cols)
y = df["Exited"]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

# 3. Train-Test Split (80% train, 20% test, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle class imbalance ratio for XGBoost
neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
scale_pos_weight = neg / pos

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ]
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()

# 4. Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=5,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

best_name = None
best_auc = -1.0
best_model = None

print("=== MODEL EVALUATION RESULTS ===")
for name, clf in models.items():
    clf.fit(X_train_proc, y_train)
    preds = clf.predict(X_test_proc)
    probs = clf.predict_proba(X_test_proc)[:, 1]

    acc = accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC-AUC  : {auc:.4f}")

    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_model = clf

print(f"\nBest Model (by ROC-AUC): {best_name} ({best_auc:.4f})")

# Save preprocessor & best model for Streamlit dashboard
joblib.dump(preprocessor, "preprocessor.joblib")
joblib.dump(best_model, "best_churn_model.joblib")
joblib.dump(best_name, "best_model_name.joblib")

# 5. SHAP Explanation on XGBoost
xgb_model = models["XGBoost"]
X_test_dense = X_test_proc.toarray() if hasattr(X_test_proc, "toarray") else X_test_proc
explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_dense)

plt.figure(figsize=(10, 6))
shap.summary_plot(shap_values, X_test_dense, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary.png", dpi=150)
plt.close()

print("Saved: preprocessor.joblib, best_churn_model.joblib, best_model_name.joblib, shap_summary.png")