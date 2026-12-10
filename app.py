from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank Customer Churn Dashboard", layout="wide")

@st.cache_data
def load_data():
    return pd.read_csv("European_Bank.csv")

@st.cache_resource
def load_artifacts():
    preprocessor = joblib.load("preprocessor.joblib")
    model = joblib.load("best_churn_model.joblib")
    model_name = joblib.load("best_model_name.joblib")
    return preprocessor, model, model_name

df = load_data()
preprocessor, model, model_name = load_artifacts()

st.title("🏦 Bank Customer Churn Analysis & Prediction Dashboard")
st.caption("Exploratory Data Analysis, Feature Engineering, Predictive Modeling & SHAP Explainability")

# Sidebar filters
st.sidebar.header("Filter Dataset")
geo_options = ["All"] + sorted(df["Geography"].unique().tolist())
selected_geo = st.sidebar.selectbox("Geography", geo_options)

filtered_df = df if selected_geo == "All" else df[df["Geography"] == selected_geo]

# Top KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Customers", f"{len(filtered_df):,}")
c2.metric("Churned Customers", f"{int(filtered_df['Exited'].sum()):,}")
c3.metric("Churn Rate", f"{filtered_df['Exited'].mean() * 100:.2f}%")
c4.metric("Best Model", str(model_name))

st.divider()

tab1, tab2, tab3 = st.tabs(["📊 EDA & Insights", "🔍 SHAP Feature Impact", "🎯 Predict Customer Churn"])

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Churn Rate by Geography")
        geo_churn = (filtered_df.groupby("Geography")["Exited"].mean() * 100).round(2)
        st.bar_chart(geo_churn)
    with col_b:
        st.subheader("Churn Rate by Number of Products")
        prod_churn = (filtered_df.groupby("NumOfProducts")["Exited"].mean() * 100).round(2)
        st.bar_chart(prod_churn)

    st.subheader("Churn Rate by Active Membership (0=Inactive, 1=Active)")
    act_churn = (filtered_df.groupby("IsActiveMember")["Exited"].mean() * 100).round(2)
    st.bar_chart(act_churn)

    img_c1, img_c2 = st.columns(2)
    if Path("churn_overview.png").exists():
        img_c1.image("churn_overview.png", caption="Churn Overview", use_container_width=True)
    if Path("age_vs_churn.png").exists():
        img_c2.image("age_vs_churn.png", caption="Age vs Churn", use_container_width=True)

with tab2:
    st.subheader("Global Feature Importance (SHAP Summary)")
    if Path("shap_summary.png").exists():
        st.image("shap_summary.png", caption="SHAP Summary Plot", use_container_width=True)
    else:
        st.info("shap_summary.png not found.")

with tab3:
    st.subheader("Enter Customer Details for Churn Prediction")
    p1, p2, p3 = st.columns(3)

    with p1:
        credit_score = st.number_input("Credit Score", min_value=300, max_value=900, value=650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Age", min_value=18, max_value=95, value=40)

    with p2:
        tenure = st.slider("Tenure (Years)", min_value=0, max_value=10, value=5)
        balance = st.number_input("Account Balance", min_value=0.0, max_value=300000.0, value=85000.0, step=1000.0)
        num_products = st.selectbox("Number of Products", [1, 2, 3, 4])
        has_cr_card = st.selectbox("Has Credit Card (1=Yes, 0=No)", [1, 0])

    with p3:
        is_active = st.selectbox("Is Active Member (1=Yes, 0=No)", [1, 0])
        est_salary = st.number_input("Estimated Salary", min_value=0.0, max_value=250000.0, value=100000.0, step=1000.0)

    if st.button("Predict Churn Risk", type="primary"):
        bal_to_sal = balance / (est_salary + 1.0)
        is_zero_bal = int(balance == 0)
        inactive_high_bal = int((is_active == 0) and (balance > df["Balance"].median()))
        if age <= 30:
            age_grp = "18-30"
        elif age <= 45:
            age_grp = "31-45"
        elif age <= 60:
            age_grp = "46-60"
        else:
            age_grp = "60+"

        input_df = pd.DataFrame([{
            "CreditScore": credit_score,
            "Geography": geography,
            "Gender": gender,
            "Age": age,
            "Tenure": tenure,
            "Balance": balance,
            "NumOfProducts": num_products,
            "HasCrCard": has_cr_card,
            "IsActiveMember": is_active,
            "EstimatedSalary": est_salary,
            "BalanceToSalary": bal_to_sal,
            "IsZeroBalance": is_zero_bal,
            "InactiveHighBalance": inactive_high_bal,
            "AgeGroup": age_grp,
        }])

        X_inp = preprocessor.transform(input_df)
        prob = float(model.predict_proba(X_inp)[0, 1])
        pred = int(prob >= 0.5)

        st.markdown("### Prediction Result")
        st.metric("Churn Probability", f"{prob * 100:.2f}%")
        if pred == 1:
            st.error("High Churn Risk: Customer is likely to exit.")
        else:
            st.success("Low Churn Risk: Customer is likely to stay.")