# Executive Summary: Bank Customer Churn Risk Scoring & Intelligence System

## Overview
This summary presents a predictive churn risk scoring system developed on 10,000 retail bank customer records to support transparent risk assessment, customer retention insights, and banking stability for government and institutional stakeholders.

## Key Takeaways
- **Churn Baseline:** 20.37% (2,037 of 10,000) customers churned and 79.63% (7,963) were retained, with clean data (0 missing/duplicate rows).
- **Key Predictors:** Gradient Boosting (ROC-AUC: 0.8682) highlights Age, NumOfProducts, EngagementProductInteraction, Balance, and regional/activity factors (such as Germany at 32.44% churn) as major drivers.
- **Proactive & Explainable Risk Scoring:** Probability scores (0-1), feature importance rankings, and what-if scenario simulation enable targeted, explainable retention strategies instead of reactive measures.

## Stakeholder Value
Supports financial sector stability, model interpretability/governance, and practical policy/operational review via an interactive Streamlit dashboard.
