import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

df = pd.read_csv("data/processed_bank_churn.csv")
X = df.drop(columns=["Exited"])
y = df["Exited"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

results = []
best_auc = -1
best_name = None
best_model = None

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    results.append({
        "Model": name,
        "Accuracy": round(acc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "ROC_AUC": round(auc, 4)
    })
    if auc > best_auc:
        best_auc = auc
        best_name = name
        best_model = model

res_df = pd.DataFrame(results)
print("=== MODEL EVALUATION COMPARISON ===")
print(res_df.to_string(index=False))
print("\nBest Model by ROC-AUC:", best_name, "^(", best_auc, "^)")

tree_model = models["Gradient Boosting"]
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": tree_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\n=== TOP 10 FEATURE IMPORTANCES ^(GRADIENT BOOSTING^) ===")
print(feat_imp.head(10).to_string(index=False))

os.makedirs("app/artifacts", exist_ok=True)
joblib.dump(best_model, "app/artifacts/best_churn_model.joblib")
joblib.dump(list(X.columns), "app/artifacts/feature_columns.joblib")
res_df.to_csv("app/artifacts/model_metrics.csv", index=False)
feat_imp.to_csv("app/artifacts/feature_importance.csv", index=False)
print("\nSaved artifacts to app/artifacts/")
