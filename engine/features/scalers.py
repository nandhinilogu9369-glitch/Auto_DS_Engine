"""
Scaling Engine
--------------
Applies feature scaling based on downstream model requirements.

Rules:
- Linear / Logistic Regression, KNN -> scaling required
- Tree-based models -> no scaling

Supported scalers:
- Standard scaling
- Min-Max scaling
"""

import pandas as pd

class ScalerEngine:
    def __init__(self, method: str = "standard"):
        """
        method: 'standard' or 'minmax'
        """
        if method not in {"standard", "minmax"}:
            raise ValueError("Scaling method must be 'standard' or 'minmax'")
        self.method = method
        self.scaler_params = {}

    def fit_transform(self, df: pd.DataFrame, numerical_columns):
        scaled_df = df.copy()

        for col in numerical_columns:
            series = df[col]

            if self.method == "standard":
                mean = series.mean()
                std = series.std()
                std = std if std != 0 else 1.0

                scaled_df[col] = (series - mean) / std
                self.scaler_params[col] = {
                    "method": "standard",
                    "mean": round(float(mean), 6),
                    "std": round(float(std), 6)
                }

            elif self.method == "minmax":
                min_val = series.min()
                max_val = series.max()
                denom = (max_val - min_val) if max_val != min_val else 1.0

                scaled_df[col] = (series - min_val) / denom
                self.scaler_params[col] = {
                    "method": "minmax",
                    "min": round(float(min_val), 6),
                    "max": round(float(max_val), 6)
                }

        return scaled_df

    def get_scaling_report(self):
        return self.scaler_params


if __name__ == "__main__":
    df = pd.read_csv("data/sample.csv")
    numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns

    scaler = ScalerEngine(method="standard")
    scaled_df = scaler.fit_transform(df, numeric_cols)

    print(scaled_df.head())
    print("Scaling report:", scaler.get_scaling_report())
