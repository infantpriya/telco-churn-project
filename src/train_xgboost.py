
import os, joblib
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from src.utils import load_data, preprocess, split_xy

BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DATA_PATH = os.path.join(BASE, 'data', 'WA_Fn-UseC_-Telco-Customer-Churn.csv')
OUT_DIR = os.path.join(BASE, 'outputs', 'model')
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_OUT = os.path.join(OUT_DIR, 'xgboost_model.pkl')
METRICS_OUT = os.path.join(OUT_DIR, 'xgboost_metrics.txt')

def main():
    df = load_data(DATA_PATH)
    df = preprocess(df)
    X_train, X_test, y_train, y_test = split_xy(df)
    model = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_estimators=150)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:,1]
    acc = accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    print('XGBoost Accuracy:', acc)
    print('XGBoost AUC:', auc)
    print(classification_report(y_test, preds))
    joblib.dump(model, MODEL_OUT)
    with open(METRICS_OUT, 'w') as f:
        f.write(f"Accuracy: {acc:.4f}\nAUC: {auc:.4f}\n")

if __name__ == '__main__':
    main()
