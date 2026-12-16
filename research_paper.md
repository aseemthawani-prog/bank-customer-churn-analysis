# Predictive Modeling and Risk Scoring for Bank Customer Churn

## 1. Abstract & Background
Customer churn directly impacts retail banks' Customer Lifetime Value (CLV), revenue stability, cross-sell and upsell potential, and long-term competitiveness. Traditional churn analysis explains why churn occurred retrospectively, whereas modern banking requires proactive early risk scoring to support targeted retention campaigns and personalized offers. This project builds a predictive churn intelligence system on a 10,000-record bank customer dataset (European_Bank.csv, 14 raw columns) to assign churn probabilities (Exited: 1 = churned, 0 = retained), identify key churn drivers, and provide an interactive Streamlit decision-support dashboard.

## 2. Exploratory Data Analysis (EDA) & Key Insights
- **Dataset Quality:** 10,000 rows, 0 missing values, and 0 duplicate records.
- **Target Distribution:** 7,963 retained (Exited = 0, 79.63%) and 2,037 churned (Exited = 1, 20.37%).
- **Geography:** Germany shows a higher churn rate (32.44%) than France (16.15%) and Spain (16.67%).
- **Gender & Activity:** Female customers churn at 25.07% vs. male customers at 16.46%. Inactive members (IsActiveMember = 0) churn at 26.85% vs. active members (14.27%).
- **Product Count:** Customers with 2 products have the lowest churn (7.58%), whereas 1 product (27.71%), 3 products (82.71%), and 4 products (100.00%) show much higher churn.

## 3. Methodology & Feature Engineering
Removed non-informative/identifier fields (CustomerId, Surname, Year), applied one-hot encoding to Geography and Gender (10,000 rows x 16 columns in data/processed_bank_churn.csv), and engineered BalanceToSalaryRatio, ProductDensity, EngagementProductInteraction, and AgeTenureInteraction. Models were evaluated using a stratified 80/20 train-test split.

## 4. Model Evaluation & Explainability
- Logistic Regression: Accuracy 0.8065, Precision 0.5735, Recall 0.1916, F1-Score 0.2873, ROC-AUC 0.7734
- Decision Tree: Accuracy 0.8595, Precision 0.7788, Recall 0.4324, F1-Score 0.5561, ROC-AUC 0.8386
- Random Forest: Accuracy 0.8715, Precision 0.8409, Recall 0.4545, F1-Score 0.5901, ROC-AUC 0.8640
- Gradient Boosting (Best Model): Accuracy 0.8690, Precision 0.7866, Recall 0.4889, F1-Score 0.6030, ROC-AUC 0.8682

Top churn drivers by feature importance: Age (0.3858), NumOfProducts (0.2844), EngagementProductInteraction (0.0976), Balance (0.0615), and Geography_Germany (0.0594).

## 5. Recommendations
- Focus retention outreach on high-risk segments and disengagement signals rather than generic mass campaigns.
- Track product holding and member activity together when designing retention and cross-sell actions.
- Use the Streamlit dashboard (risk calculator, probability distribution, feature importance, and what-if scenario simulator) for decision support.
