import os
import joblib
import shap
import matplotlib.pyplot as plt
from src.utils import load_data, preprocess, split_xy

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(BASE, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
MODEL_PATH = os.path.join(BASE, 'outputs', 'model', 'xgboost_model.pkl')
OUT_DIR = os.path.join(BASE, 'outputs', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    df = load_data(DATA_PATH)
    df = preprocess(df)

    X_train, X_test, y_train, y_test = split_xy(df)

    model = joblib.load(MODEL_PATH)

    # IMPORTANT FIX: older stable TreeExplainer
    explainer = shap.TreeExplainer(model)

    # Use only a sample for speed
    X_sample = X_test.sample(300, random_state=42)

    # SHAP values
    shap_values = explainer.shap_values(X_sample)

    # Summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "xgboost_shap_summary.png"), dpi=150)
    plt.close()

    print("SHAP plot saved at outputs/figures/xgboost_shap_summary.png")

if __name__ == "__main__":
    main()
