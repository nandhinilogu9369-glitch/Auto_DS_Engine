import pandas as pd


class DataProfiler:
    def __init__(self, data_path):
        self.data_path = data_path

    def profile(self):
        df = pd.read_csv(self.data_path)

        # Basic cleaning
        df = df.dropna(axis=0)

        return df
