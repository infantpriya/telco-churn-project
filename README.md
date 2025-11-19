# Telco Customer Churn Prediction — XGBoost + LightGBM + SHAP Explainability

This project builds two machine learning classification models (XGBoost and LightGBM) to predict **customer churn** using the popular *Telco Customer Churn* dataset.  
It also provides **global and local explainability** using SHAP (SHapley Additive exPlanations).



##  Features
✔ XGBoost Model  
✔ LightGBM Model  
✔ SHAP Global Explanations  
✔ SHAP Local Explanations  
✔ Model Comparison (AUC, Accuracy, Precision, Recall)  
✔ Clean, reproducible project structure  



##  Project Structure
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
│ └─ figures/
├─ notebooks/
│ └─ churn_analysis.ipynb
├─ requirements.txt
├─ README.md
└─ .gitignore




##  Dataset
Dataset: **Telco Customer Churn (IBM Sample Dataset)**  
Rows: 7043  
Columns: 21  
Target: `Churn` (Yes/No)



##  Installation

### 1. Create virtual environment

python -m venv venv
venv\Scripts\activate # Windows


### 2. Install dependencies


pip install -r requirements.txt




##  Train Models

### Train XGBoost


python -m src.train_xgboost



### Train LightGBM


python -m src.train_lightgbm




Models are saved to:


outputs/model/



##  Model Comparison



python -m src.model_compare




##  SHAP Explainability

### XGBoost SHAP


python -m src.explain_xgboost


### LightGBM SHAP


python -m src.explain_lightgbm


Plots saved at:

outputs/figures/



##  Business Insights (Based on SHAP)

###  Top factors increasing churn:
- Month-to-month contract  
- No internet security  
- High monthly charges  
- Electronic check payment method  
- Fiber optic internet  

###  Top factors reducing churn:
- Long tenure  
- Two-year contract  
- Automatic bank / credit card payment  
- Tech support enabled  
- Lower monthly charges  

###  Recommendations
1. **Convert high-risk customers to longer-term contracts**  
   Offer incentives to switch from month-to-month plans.

2. **Bundle security/tech support services**  
   Customers without add-ons churn more.

3. **Run targeted discounts for high bill customers**  
   Reduce monthly charges for those in the top quartile.



##  Notebook

notebooks/churn_analysis.ipynb

Includes:  
EDA → Preprocessing → Model Training → SHAP → Business Insights



##  Author
Infant Mychiline Priya R



