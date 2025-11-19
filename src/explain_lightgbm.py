import os
import joblib
import shap
import matplotlib.pyplot as plt
from src.utils import load_data, preprocess, split_xy

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(BASE, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
MODEL_PATH = os.path.join(BASE, 'outputs', 'model', 'lightgbm_model.pkl')
OUT_DIR = os.path.join(BASE, 'outputs', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    df = load_data(DATA_PATH)
    df = preprocess(df)

    X_train, X_test, y_train, y_test = split_xy(df)

    model = joblib.load(MODEL_PATH)

    explainer = shap.TreeExplainer(model)
    X_sample = X_test.sample(300, random_state=42)
    shap_values = explainer.shap_values(X_sample)

    plt.figure()
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "lightgbm_shap_summary.png"), dpi=150)
    plt.close()

    print("LightGBM SHAP plot saved at outputs/figures/lightgbm_shap_summary.png")

if __name__ == "__main__":
    main()
