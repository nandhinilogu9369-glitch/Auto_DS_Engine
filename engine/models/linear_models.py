"""
Linear & Logistic Regression (From Scratch)
-----------------------------------------
No sklearn, no AutoML.
Gradient-descent based optimization with deterministic behavior.

Supported:
- Linear Regression (MSE loss)
- Logistic Regression (Binary Cross-Entropy)

Used by Auto-DS Model Zoo.
"""

import numpy as np

class LinearRegressionScratch:
    def __init__(self, lr=0.01, epochs=1000, fit_intercept=True, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.fit_intercept = fit_intercept
        self.seed = seed
        self.weights = None
        self.loss_history = []

    def _add_intercept(self, X):
        return np.c_[np.ones(X.shape[0]), X]

    def fit(self, X, y):
        np.random.seed(self.seed)
        X = np.array(X)
        y = np.array(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        self.weights = np.random.randn(X.shape[1]) * 0.01

        for _ in range(self.epochs):
            y_pred = X @ self.weights
            error = y_pred - y
            gradient = (X.T @ error) / len(y)
            self.weights -= self.lr * gradient
            loss = np.mean(error ** 2)
            self.loss_history.append(loss)

    def predict(self, X):
        X = np.array(X)
        if self.fit_intercept:
            X = self._add_intercept(X)
        return X @ self.weights

    def score(self, X, y):
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

    def feature_importance(self, feature_names):
        coef = self.weights[1:] if self.fit_intercept else self.weights
        return dict(zip(feature_names, coef))


class LogisticRegressionScratch:
    def __init__(self, lr=0.01, epochs=1000, fit_intercept=True, seed=42):
        self.lr = lr
        self.epochs = epochs
        self.fit_intercept = fit_intercept
        self.seed = seed
        self.weights = None
        self.loss_history = []

    def _add_intercept(self, X):
        return np.c_[np.ones(X.shape[0]), X]

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        np.random.seed(self.seed)
        X = np.array(X)
        y = np.array(y)

        if self.fit_intercept:
            X = self._add_intercept(X)

        self.weights = np.random.randn(X.shape[1]) * 0.01

        for _ in range(self.epochs):
            linear_output = X @ self.weights
            y_pred = self._sigmoid(linear_output)
            error = y_pred - y
            gradient = (X.T @ error) / len(y)
            self.weights -= self.lr * gradient

            loss = -np.mean(
                y * np.log(y_pred + 1e-9) + (1 - y) * np.log(1 - y_pred + 1e-9)
            )
            self.loss_history.append(loss)

    def predict_proba(self, X):
        X = np.array(X)
        if self.fit_intercept:
            X = self._add_intercept(X)
        return self._sigmoid(X @ self.weights)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

    def feature_importance(self, feature_names):
        coef = self.weights[1:] if self.fit_intercept else self.weights
        return dict(zip(feature_names, coef))


if __name__ == '__main__':
    # Quick sanity test
    from sklearn.datasets import make_regression, make_classification

    Xr, yr = make_regression(n_samples=200, n_features=5, noise=5)
    lr = LinearRegressionScratch(lr=0.01, epochs=500)
    lr.fit(Xr, yr)
    print("Linear R2:", lr.score(Xr, yr))

    Xc, yc = make_classification(n_samples=200, n_features=5)
    logr = LogisticRegressionScratch(lr=0.1, epochs=500)
    logr.fit(Xc, yc)
    print("Logistic Acc:", logr.score(Xc, yc))
