import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Customer Churn Risk Scoring", layout="wide")
st.title("Predictive Modeling and Risk Scoring for Bank Customer Churn")
st.caption("Interactive Churn Intelligence System - Gradient Boosting Model")

model = joblib.load("app/artifacts/best_churn_model.joblib")
feature_cols = joblib.load("app/artifacts/feature_columns.joblib")
metrics_df = pd.read_csv("app/artifacts/model_metrics.csv")
feat_imp_df = pd.read_csv("app/artifacts/feature_importance.csv")
df_proc = pd.read_csv("data/processed_bank_churn.csv")

st.sidebar.header("Customer Profile & Scenario Inputs")
credit_score = st.sidebar.slider("CreditScore", 300, 900, 650)
age = st.sidebar.slider("Age", 18, 92, 40)
tenure = st.sidebar.slider("Tenure ^(Years with Bank^)", 0, 10, 5)
balance = st.sidebar.number_input("Balance", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
num_products = st.sidebar.selectbox("NumOfProducts", [1, 2, 3, 4], index=0)
has_cr_card = st.sidebar.selectbox("HasCrCard ^(1=Yes, 0=No^)", [1, 0], index=0)
is_active = st.sidebar.selectbox("IsActiveMember ^(1=Active, 0=Inactive^)", [1, 0], index=1)
est_salary = st.sidebar.number_input("EstimatedSalary", min_value=0.0, max_value=300000.0, value=100000.0, step=1000.0)
geography = st.sidebar.selectbox("Geography", ["France", "Germany", "Spain"], index=0)
gender = st.sidebar.selectbox("Gender", ["Female", "Male"], index=0)
threshold = st.sidebar.slider("Churn Flag Threshold", 0.10, 0.90, 0.50, 0.05)

bal_salary_ratio = balance / (est_salary + 1e-5)
prod_density = num_products / (tenure + 1)
eng_prod_inter = is_active * num_products
age_tenure_inter = age * tenure

input_row = {
    "CreditScore": credit_score,
    "Age": age,
    "Tenure": tenure,
    "Balance": balance,
    "NumOfProducts": num_products,
    "HasCrCard": has_cr_card,
    "IsActiveMember": is_active,
    "EstimatedSalary": est_salary,
    "BalanceToSalaryRatio": bal_salary_ratio,
    "ProductDensity": prod_density,
    "EngagementProductInteraction": eng_prod_inter,
    "AgeTenureInteraction": age_tenure_inter,
    "Geography_Germany": 1 if geography == "Germany" else 0,
    "Geography_Spain": 1 if geography == "Spain" else 0,
    "Gender_Male": 1 if gender == "Male" else 0
}

input_df = pd.DataFrame([input_row])[feature_cols]
churn_prob = float(model.predict_proba(input_df)[:, 1][0])
churn_flag = int(churn_prob >= threshold)

col1, col2, col3 = st.columns(3)
col1.metric("Churn Probability ^(0-1^)", f"{churn_prob:.4f}")
col2.metric("Churn Risk Flag", "HIGH RISK ^(1^)" if churn_flag == 1 else "RETAINED ^(0^)")
col3.metric("Engagement-Product Score", eng_prod_inter)

st.subheader("1. Customer Churn Probability Distribution across Dataset")
all_probs = model.predict_proba(df_proc[feature_cols])[:, 1]
hist_counts, bin_edges = np.histogram(all_probs, bins=20, range=(0.0, 1.0))
dist_df = pd.DataFrame({"Customer Count": hist_counts}, index=[f"{bin_edges[i]:.2f}-{bin_edges[i+1]:.2f}" for i in range(len(hist_counts))])
st.bar_chart(dist_df)

st.subheader("2. Feature Importance Dashboard")
st.bar_chart(feat_imp_df.set_index("Feature")["Importance"])

st.subheader("3. What-If Scenario Simulator ^(Engagement & Product Adjustments^)")
sim_active = st.selectbox("Simulated IsActiveMember", [1, 0], index=0 if is_active == 1 else 1, key="sim_act")
sim_products = st.selectbox("Simulated NumOfProducts", [1, 2, 3, 4], index=1, key="sim_prod")
sim_row = input_row.copy()
sim_row["IsActiveMember"] = sim_active
sim_row["NumOfProducts"] = sim_products
sim_row["EngagementProductInteraction"] = sim_active * sim_products
sim_row["ProductDensity"] = sim_products / (tenure + 1)
sim_df = pd.DataFrame([sim_row])[feature_cols]
sim_prob = float(model.predict_proba(sim_df)[:, 1][0])
delta_prob = sim_prob - churn_prob
st.write(f"Current Probability: **{churn_prob:.4f}**  |  Simulated Probability: **{sim_prob:.4f}**  |  Change: **{delta_prob:+.4f}**")

st.subheader("4. Model Evaluation Summary")
st.dataframe(metrics_df, use_container_width=True)
