"""
Hyperparameter Tuning Engine (Manual Search)
-------------------------------------------
Implements deterministic, library-free hyperparameter search for Auto-DS.

Supported strategies:
- Grid search (exhaustive)
- Random search (seeded)

No AutoML, no sklearn, no MLflow.
"""

import itertools
import json
import os
import numpy as np
from copy import deepcopy

from engine.models.linear_models import LinearRegressionScratch, LogisticRegressionScratch
from engine.models.decision_tree import DecisionTreeScratch
from engine.models.gradient_boosting import GradientBoostingScratch


class HyperparameterSearch:
    def __init__(self, task: str, seed: int = 42, out_dir="experiments/hparam"):
        self.task = task
        self.seed = seed
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        np.random.seed(seed)
        self.results = []

    # -----------------------------
    # Model Factory with Params
    # -----------------------------
    def _build_model(self, model_name: str, params: dict):
        if model_name == "linear":
            return LinearRegressionScratch(**params)
        if model_name == "logistic":
            return LogisticRegressionScratch(**params)
        if model_name == "decision_tree":
            return DecisionTreeScratch(task=self.task, **params)
        if model_name == "gradient_boosting":
            return GradientBoostingScratch(task=self.task, **params)
        raise ValueError(f"Unknown model {model_name}")

    # -----------------------------
    # Grid Search
    # -----------------------------
    def grid_search(self, model_name, param_grid, X_train, y_train, X_val, y_val):
        keys = list(param_grid.keys())
        combinations = list(itertools.product(*param_grid.values()))

        best_score = -1e9
        best_cfg = None
        best_model = None

        for values in combinations:
            params = dict(zip(keys, values))
            model = self._build_model(model_name, params)
            model.fit(X_train, y_train)
            score = model.score(X_val, y_val)

            record = {
                "model": model_name,
                "params": deepcopy(params),
                "score": score
            }
            self.results.append(record)

            if score > best_score:
                best_score = score
                best_cfg = params
                best_model = model

        self._save_results(model_name, "grid")
        return best_model, best_cfg, best_score

    # -----------------------------
    # Random Search
    # -----------------------------
    def random_search(self, model_name, param_space, n_iter, X_train, y_train, X_val, y_val):
        best_score = -1e9
        best_cfg = None
        best_model = None

        for _ in range(n_iter):
            params = {
                k: np.random.choice(v) for k, v in param_space.items()
            }
            model = self._build_model(model_name, params)
            model.fit(X_train, y_train)
            score = model.score(X_val, y_val)

            record = {
                "model": model_name,
                "params": deepcopy(params),
                "score": score
            }
            self.results.append(record)

            if score > best_score:
                best_score = score
                best_cfg = params
                best_model = model

        self._save_results(model_name, "random")
        return best_model, best_cfg, best_score

    # -----------------------------
    # Persistence
    # -----------------------------
    def _save_results(self, model_name, strategy):
        path = os.path.join(self.out_dir, f"{model_name}_{strategy}.json")
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2)


if __name__ == "__main__":
    # Minimal sanity check
    import numpy as np

    X = np.random.randn(200, 5)
    y = (X[:, 0] + X[:, 1] > 0).astype(int)

    X_train, X_val = X[:150], X[150:]
    y_train, y_val = y[:150], y[150:]

    search = HyperparameterSearch(task="classification")

    param_grid = {
        "lr": [0.01, 0.05],
        "epochs": [300, 600]
    }

    model, cfg, score = search.grid_search(
        "logistic",
        param_grid,
        X_train,
        y_train,
        X_val,
        y_val
    )

    print("Best cfg:", cfg)
    print("Best score:", score)
