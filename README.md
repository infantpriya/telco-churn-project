#  Telco Customer Churn Prediction  
### XGBoost + LightGBM + SHAP Explainability (End-to-End ML Project)

This project predicts **customer churn** using the IBM *Telco Customer Churn* dataset.  
It includes **two ML models (XGBoost & LightGBM)** and **SHAP-based model explainability** to understand *why* customers churn.

This project was developed for learning and to demonstrate a reproducible machine-learning workflow.


#  Key Features

### ✔ Machine Learning Models
- **XGBoost Classifier**
- **LightGBM Classifier**

### ✔ Explainability (SHAP)
- Global explanation: SHAP Summary Plot
- Feature importance (mean absolute SHAP values)
- Model comparison

### ✔ Clean & Reproducible ML Pipeline
- Training scripts  
- SHAP scripts  
- Model comparison  
- Notebook for EDA + analysis  



#  Project Structure

telco-churn-project/
├─ data/
│ └─ WA_Fn-UseC_-Telco-Customer-Churn.csv
├─ src/
│ ├─ utils.py
│ ├─ train_xgboost.py
│ ├─ train_lightgbm.py
│ ├─ explain_xgboost.py
│ ├─ explain_lightgbm.py
│ └─ model_compare.py
├─ outputs/
│ ├─ model/
│ │ ├─ xgboost_model.pkl
│ │ ├─ lightgbm_model.pkl
│ │ ├─ xgboost_metrics.txt
│ │ └─ lightgbm_metrics.txt
│ └─ figures/
│ ├─ xgboost_shap_summary.png
│ └─ lightgbm_shap_summary.png
├─ notebooks/
│ └─ churn_analysis.ipynb
├─ requirements.txt
└─ README.md




#  Dataset

**IBM Telco Customer Churn Dataset**  
- Rows: **7043**  
- Columns: **21**  
- Target: **Churn (Yes/No)**  

This dataset includes:  
- customer demographics  
- subscription details  
- billing/payment behavior  
- value-added services  



#  Installation & Setup

###  Create Virtual Environment

python -m venv venv
venv\Scripts\activate # Windows



###  Install Dependencies


pip install -r requirements.txt




#  Model Training

### Train XGBoost


python -m src.train_xgboost


### Train LightGBM


python -m src.train_lightgbm


Models will be saved in:


outputs/model/




#  Model Evaluation & Comparison

Compare metrics:


python -m src.model_compare


Metrics include:
- Accuracy
- AUC
- Precision
- Recall



# 🔍 Explainability (SHAP)

### Generate XGBoost SHAP Summary


python -m src.explain_xgboost


### Generate LightGBM SHAP Summary


python -m src.explain_lightgbm


SHAP plots are saved in:


outputs/figures/




#  Business Insights (Derived from SHAP)

###  Top Factors Increasing Churn
1. **Month-to-Month Contract**
2. **High Monthly Charges**
3. **Electronic Check Payment**
4. **No Internet Security**
5. **Fiber Optic Internet**

###  Top Factors Reducing Churn
1. **Long Tenure**
2. **Two-Year Contracts**
3. **Credit Card / Bank Auto Pay**
4. **Tech Support Enabled**
5. **Lower Monthly Charges**



#  Business Recommendations

###  Convert Customers to Long-Term Contracts  
Month-to-month customers are the most likely to churn.  
→ Offer discounts for upgrading to 1-year and 2-year contracts.

###  Bundle Security & Tech Support Add-Ons  
Customers without these add-ons show higher churn risk.  
→ Provide bundle discounts for security + tech support.

###  Reduce High-Bill Churn  
High monthly charges strongly correlate with churn.  
→ Create loyalty or retention discounts for high-value customers.



#  Notebook (EDA + Analysis)
Open:


notebooks/churn_analysis.ipynb


Includes:
- Exploratory Data Analysis  
- Preprocessing  
- Model Training  
- SHAP  
- Insights  



#  Tools & Technologies

- Python 3  
- XGBoost  
- LightGBM  
- SHAP  
- Scikit-Learn  
- Pandas  
- Matplotlib/Seaborn  


# Power BI Dashboard

A two-page interactive dashboard built using Microsoft Power BI Desktop to explore customer churn patterns.

### Dashboard Features
- Total customers, churned customers, and overall churn rate.
- Churn analysis by contract type, internet service, payment method, and senior citizen status.
- Customer service analysis by tech support and online security.

### Key Metrics
- Total Customers: 7,043
- Churned Customers: 1,869
- Overall Churn Rate: 26.54%

### Dashboard Files and Screenshots

[View Power BI Dashboard, Screenshots and Project Documentation](powerbi-dashboard/README.md)

[Download the Power BI Report](powerbi-dashboard/Telco_Customer_Churn_Dashboard.pbix)


#  Author
Infant Mychiline Priya R

---

#  Acknowledgements
Dataset source: IBM Sample Data (Telco Customer Churn)


