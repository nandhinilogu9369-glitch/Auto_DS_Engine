"""
Encoding Engine
---------------
Automatically selects and applies encoding strategies
based on feature cardinality and type.

Strategies:
- Binary categorical -> Label encoding
- Low-cardinality categorical -> One-hot encoding
- High-cardinality categorical -> Frequency encoding
"""

import pandas as pd

class EncoderEngine:
    def __init__(self, low_card_threshold: int = 10):
        """
        low_card_threshold: max unique values to be treated as low-cardinality
        """
        self.low_card_threshold = low_card_threshold
        self.encoding_maps = {}

    def fit_transform(self, df: pd.DataFrame, categorical_columns):
        encoded_df = df.copy()

        for col in categorical_columns:
            unique_vals = df[col].dropna().unique()
            n_unique = len(unique_vals)

            # Binary categorical → label encoding
            if n_unique == 2:
                mapping = {val: idx for idx, val in enumerate(unique_vals)}
                encoded_df[col] = df[col].map(mapping)
                self.encoding_maps[col] = {
                    "type": "label",
                    "mapping": mapping
                }

            # Low-cardinality → one-hot encoding
            elif n_unique <= self.low_card_threshold:
                dummies = pd.get_dummies(df[col], prefix=col)
                encoded_df = pd.concat([encoded_df.drop(columns=[col]), dummies], axis=1)
                self.encoding_maps[col] = {
                    "type": "one_hot",
                    "categories": list(dummies.columns)
                }

            # High-cardinality → frequency encoding
            else:
                freq = df[col].value_counts(normalize=True)
                encoded_df[col] = df[col].map(freq)
                self.encoding_maps[col] = {
                    "type": "frequency",
                    "mapping": freq.to_dict()
                }

        return encoded_df

    def get_encoding_report(self):
        return self.encoding_maps


if __name__ == "__main__":
    df = pd.read_csv("data/sample.csv")
    categorical_cols = df.select_dtypes(include=["object"]).columns

    encoder = EncoderEngine()
    encoded_df = encoder.fit_transform(df, categorical_cols)

    print(encoded_df.head())
    print("Encoding report:", encoder.get_encoding_report())
