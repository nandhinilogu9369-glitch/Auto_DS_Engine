import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import (
    mutual_info_classif,
    mutual_info_regression
)


class FeatureEngineer:
    def __init__(self):
        self.feature_scores = {}
        self.encoders = {}

    def transform(self, df: pd.DataFrame, target: str, task: str):
        X = df.drop(columns=[target]).copy()
        y = df[target]

        # -----------------------------
        # 1. Encode categorical features
        # -----------------------------
        categorical_cols = X.select_dtypes(include=["object"]).columns

        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.encoders[col] = le

        # -----------------------------
        # 2. Scale numeric features
        # -----------------------------
        numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
        scaler = StandardScaler()
        X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

        # -----------------------------
        # 3. Mutual Information scoring
        # -----------------------------
        if task == "classification":
            scores = mutual_info_classif(X, y, discrete_features=False)
        elif task == "regression":
            scores = mutual_info_regression(X, y)
        else:
            raise ValueError("Invalid task type")

        self.feature_scores = dict(zip(X.columns, scores))

        # -----------------------------
        # 4. Feature pruning
        # -----------------------------
        selected_features = [
            f for f, s in self.feature_scores.items() if s > 0
        ]

        # Safety fallback
        if not selected_features:
            selected_features = list(X.columns)

        X = X[selected_features]

        return X, y
