"""
K-Nearest Neighbors (KNN) - Scratch Implementation
-------------------------------------------------
Supports regression and classification.
Optimized with vectorized distance computation.
"""

import numpy as np
from collections import Counter


class KNNScratch:
    def __init__(self, k: int = 5, task: str = "regression"):
        """
        k: number of neighbors
        task: 'regression' or 'classification'
        """
        self.k = k
        self.task = task
        self.X_train = None
        self.y_train = None

    # =============================
    # Fit
    # =============================
    def fit(self, X, y):
        self.X_train = X
        self.y_train = y

    # =============================
    # Predict
    # =============================
    def predict(self, X):
        predictions = []
        for x in X:
            preds = self._predict_single(x)
            predictions.append(preds)
        return np.array(predictions)

    def _predict_single(self, x):
        # Euclidean distance (vectorized)
        distances = np.linalg.norm(self.X_train - x, axis=1)

        # Indices of k nearest neighbors
        knn_idx = np.argsort(distances)[: self.k]
        knn_targets = self.y_train[knn_idx]

        if self.task == "regression":
            return np.mean(knn_targets)

        elif self.task == "classification":
            return self._majority_vote(knn_targets)

        else:
            raise ValueError("Task must be 'regression' or 'classification'")

    # =============================
    # Utilities
    # =============================
    def _majority_vote(self, targets):
        counter = Counter(targets)
        return counter.most_common(1)[0][0]
