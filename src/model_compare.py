
import os
BASE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
def read_metrics(p):
    if not os.path.exists(p):
        return None
    with open(p,'r') as f:
        lines = f.readlines()
    acc = lines[0].split(':')[1].strip()
    auc = lines[1].split(':')[1].strip()
    return acc, auc

x = read_metrics(os.path.join(BASE,'outputs','model','xgboost_metrics.txt'))
l = read_metrics(os.path.join(BASE,'outputs','model','lightgbm_metrics.txt'))
print('=== Comparison ===')
print('XGBoost:', x)
print('LightGBM:', l)
