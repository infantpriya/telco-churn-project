
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess(df):
    df = df.copy()
    # Clean TotalCharges and convert to numeric
    df['TotalCharges'] = df['TotalCharges'].replace(' ', np.nan)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'])
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    # Drop customerID
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])
    # Map target
    df['Churn'] = df['Churn'].map({'Yes':1,'No':0})
    # Convert SeniorCitizen to string (categorical)
    df['SeniorCitizen'] = df['SeniorCitizen'].astype(str)
    # One-hot encode object columns
    obj_cols = df.select_dtypes(include=['object']).columns.tolist()
    df = pd.get_dummies(df, columns=obj_cols, drop_first=True)
    df = df.astype(float)
    return df

def split_xy(df, target='Churn', test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
