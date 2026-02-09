"""
Gradient Boosting (From Scratch)
-------------------------------
Implements a simple stage-wise Gradient Boosting algorithm using
Decision Trees as weak learners.

Supports:
- Regression (squared error loss)
- Binary Classification (logistic loss)

No external ML libraries used.
Relies only on numpy and the internal DecisionTreeScratch.
"""

import numpy as np
from .decision_tree import DecisionTreeScratch

class GradientBoostingScratch:
    def __init__(
        self,
        n_estimators=50,
        learning_rate=0.1,
        max_depth=3,
        task="regression"
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.task = task
        self.models = []
        self.init_prediction = None

    # -----------------------------
    # Loss & Gradients
    # -----------------------------
    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def _negative_gradient(self, y, y_pred):
        if self.task == "regression":
            # Squared error loss gradient
            return y - y_pred
        else:
            # Logistic loss gradient
            prob = self._sigmoid(y_pred)
            return y - prob

    # -----------------------------
    # Training
    # -----------------------------
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)

        # Initial prediction
        if self.task == "regression":
            self.init_prediction = np.mean(y)
            y_pred = np.full_like(y, self.init_prediction, dtype=float)
        else:
            pos_ratio = np.clip(np.mean(y), 1e-9, 1 - 1e-9)
            self.init_prediction = np.log(pos_ratio / (1 - pos_ratio))
            y_pred = np.full_like(y, self.init_prediction, dtype=float)

        # Boosting iterations
        for _ in range(self.n_estimators):
            residuals = self._negative_gradient(y, y_pred)

            tree = DecisionTreeScratch(
                max_depth=self.max_depth,
                task="regression"  # trees always regress on residuals
            )
            tree.fit(X, residuals)

            update = tree.predict(X)
            y_pred += self.learning_rate * update

            self.models.append(tree)

    # -----------------------------
    # Prediction
    # -----------------------------
    def predict(self, X):
        X = np.array(X)
        y_pred = np.full(X.shape[0], self.init_prediction, dtype=float)

        for tree in self.models:
            y_pred += self.learning_rate * tree.predict(X)

        if self.task == "classification":
            return (self._sigmoid(y_pred) >= 0.5).astype(int)
        return y_pred

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba only available for classification")
        X = np.array(X)
        y_pred = np.full(X.shape[0], self.init_prediction, dtype=float)
        for tree in self.models:
            y_pred += self.learning_rate * tree.predict(X)
        return self._sigmoid(y_pred)

    # -----------------------------
    # Evaluation
    # -----------------------------
    def score(self, X, y):
        y = np.array(y)
        y_pred = self.predict(X)
        if self.task == "classification":
            return np.mean(y_pred == y)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

    # -----------------------------
    # Explainability
    # -----------------------------
    def feature_importance(self, feature_names):
        total_importance = {}
        for tree in self.models:
            tree_imp = tree.feature_importance(feature_names)
            for k, v in tree_imp.items():
                total_importance[k] = total_importance.get(k, 0) + v
        total = sum(total_importance.values()) + 1e-9
        return {k: v / total for k, v in total_importance.items()}


if __name__ == "__main__":
    from sklearn.datasets import make_regression, make_classification

    # Regression test
    Xr, yr = make_regression(n_samples=300, n_features=5, noise=15)
    gbr = GradientBoostingScratch(n_estimators=20, learning_rate=0.1, task="regression")
    gbr.fit(Xr, yr)
    print("GBR R2:", gbr.score(Xr, yr))

    # Classification test
    Xc, yc = make_classification(n_samples=300, n_features=5)
    gbc = GradientBoostingScratch(n_estimators=20, learning_rate=0.1, task="classification")
    gbc.fit(Xc, yc)
    print("GBC Acc:", gbc.score(Xc, yc))
