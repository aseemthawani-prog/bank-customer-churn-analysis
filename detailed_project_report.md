# Detailed Project Report (DPR): Predictive Modeling and Risk Scoring for Bank Customer Churn

## 1. Executive Overview
This project builds an end-to-end churn intelligence system on a 10,000-record banking dataset (`European_Bank.csv`, 14 columns) to predict customer churn probability (`0–1`), assign risk flags (`Exited`: `1` = churned, `0` = retained), identify primary churn drivers, and support retention decisions via an interactive Streamlit dashboard.

## 2. Dataset & Exploratory Data Analysis (EDA)
- **Dataset Dimensions:** 10,000 customer records and 14 columns (`Year`, `CustomerId`, `Surname`, `CreditScore`, `Geography`, `Gender`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `HasCrCard`, `IsActiveMember`, `EstimatedSalary`, `Exited`).
- **Data Quality:** 0 missing values and 0 duplicate rows.
- **Target Distribution:** 7,963 customers retained (`Exited = 0`, 79.63%) and 2,037 customers churned (`Exited = 1`, 20.37%).
- **Key Segment Patterns:**
  - **Geography:** Germany has the highest churn rate (32.44%), followed by Spain (16.67%) and France (16.15%).
  - **Gender:** Female customers churn at 25.07% compared to 16.46% for male customers.
  - **Activity Status:** Inactive members (`IsActiveMember = 0`) have a 26.85% churn rate vs. 14.27% for active members (`IsActiveMember = 1`).
  - **Number of Products:** Customers with 2 products have the lowest churn (7.58%), while 1 product (27.71%), 3 products (82.71%), and 4 products (100.00%) show higher churn.

## 3. Data Preprocessing & Feature Engineering
- **Dropped Columns:** `CustomerId`, `Surname`, and `Year` were removed.
- **Encoding:** Categorical columns `Geography` and `Gender` were one-hot encoded (`data/processed_bank_churn.csv`, final shape: `10000 x 16`).
- **Engineered Features:**
  1. `BalanceToSalaryRatio`: `Balance / (EstimatedSalary + 1e-5)`
  2. `ProductDensity`: `NumOfProducts / (Tenure + 1)`
  3. `EngagementProductInteraction`: `IsActiveMember * NumOfProducts`
  4. `AgeTenureInteraction`: `Age * Tenure`

## 4. Model Training & Evaluation
Using a stratified 80/20 train-test split, four classification models were trained and evaluated:
- **Logistic Regression:** Accuracy `0.8065`, Precision `0.5735`, Recall `0.1916`, F1-Score `0.2873`, ROC-AUC `0.7734`
- **Decision Tree:** Accuracy `0.8595`, Precision `0.7788`, Recall `0.4324`, F1-Score `0.5561`, ROC-AUC `0.8386`
- **Random Forest:** Accuracy `0.8715`, Precision `0.8409`, Recall `0.4545`, F1-Score `0.5901`, ROC-AUC `0.8640`
- **Gradient Boosting (Best Model):** Accuracy `0.8690`, Precision `0.7866`, Recall `0.4889`, F1-Score `0.6030`, ROC-AUC `0.8682`

## 5. Key Churn Drivers (Feature Importance)
Top features from Gradient Boosting:
1. `Age` (`0.385846`)
2. `NumOfProducts` (`0.284399`)
3. `EngagementProductInteraction` (`0.097621`)
4. `Balance` (`0.061499`)
5. `Geography_Germany` (`0.059426`)

## 6. Interactive Application & Deliverables
- **Streamlit Web App (`app/streamlit_app.py`):** Includes customer churn risk calculation (`0–1` probability and churn flag), probability distribution chart across the dataset, feature importance dashboard, what-if scenario simulator, and model evaluation table.
- **Documentation (`reports/`):** `research_paper.md`, `executive_summary.md`, and `detailed_project_report.md`.
