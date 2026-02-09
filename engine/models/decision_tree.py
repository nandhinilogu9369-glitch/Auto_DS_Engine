"""
Decision Tree (From Scratch)
---------------------------
CART-style binary decision tree supporting:
- Regression (MSE split)
- Classification (Gini impurity)

No sklearn. Pure numpy.
Used as a core model and as a base learner for Gradient Boosting.
"""

import numpy as np

class TreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value  # leaf value

class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_split=2, task="regression"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.task = task
        self.root = None
        self.feature_importances_ = {}

    # -----------------------------
    # Impurity / Loss
    # -----------------------------
    def _gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / counts.sum()
        return 1 - np.sum(probs ** 2)

    def _mse(self, y):
        return np.mean((y - np.mean(y)) ** 2)

    # -----------------------------
    # Best Split Finder
    # -----------------------------
    def _best_split(self, X, y):
        best_feature, best_thresh = None, None
        best_gain = -np.inf

        base_impurity = self._gini(y) if self.task == "classification" else self._mse(y)

        n_features = X.shape[1]

        for feature in range(n_features):
            thresholds = np.unique(X[:, feature])
            for thresh in thresholds:
                left_idx = X[:, feature] <= thresh
                right_idx = X[:, feature] > thresh

                if left_idx.sum() == 0 or right_idx.sum() == 0:
                    continue

                y_left, y_right = y[left_idx], y[right_idx]

                if self.task == "classification":
                    impurity = (
                        len(y_left) / len(y) * self._gini(y_left)
                        + len(y_right) / len(y) * self._gini(y_right)
                    )
                else:
                    impurity = (
                        len(y_left) / len(y) * self._mse(y_left)
                        + len(y_right) / len(y) * self._mse(y_right)
                    )

                gain = base_impurity - impurity

                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_thresh = thresh

        return best_feature, best_thresh, best_gain

    # -----------------------------
    # Tree Builder
    # -----------------------------
    def _build_tree(self, X, y, depth):
        if (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(np.unique(y)) == 1
        ):
            leaf_value = (
                np.mean(y) if self.task == "regression" else np.bincount(y).argmax()
            )
            return TreeNode(value=leaf_value)

        feature, thresh, gain = self._best_split(X, y)

        if feature is None:
            leaf_value = (
                np.mean(y) if self.task == "regression" else np.bincount(y).argmax()
            )
            return TreeNode(value=leaf_value)

        self.feature_importances_[feature] = (
            self.feature_importances_.get(feature, 0) + gain
        )

        left_idx = X[:, feature] <= thresh
        right_idx = X[:, feature] > thresh

        left = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return TreeNode(feature=feature, threshold=thresh, left=left, right=right)

    # -----------------------------
    # Public API
    # -----------------------------
    def fit(self, X, y):
        X = np.array(X)
        y = np.array(y)
        self.root = self._build_tree(X, y, depth=0)

    def _predict_one(self, x, node):
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_one(x, node.left)
        return self._predict_one(x, node.right)

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_one(x, self.root) for x in X])

    def score(self, X, y):
        y_pred = self.predict(X)
        if self.task == "classification":
            return np.mean(y_pred == y)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot

    def feature_importance(self, feature_names):
        total = sum(self.feature_importances_.values()) + 1e-9
        return {
            feature_names[k]: v / total
            for k, v in self.feature_importances_.items()
        }


if __name__ == "__main__":
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=200, n_features=4, noise=10)
    tree = DecisionTreeScratch(max_depth=4, task="regression")
    tree.fit(X, y)
    print("R2:", tree.score(X, y))
