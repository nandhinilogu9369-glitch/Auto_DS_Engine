import json
import os

class ExperimentLogger:
    def log_results(self, results):
        os.makedirs("experiments", exist_ok=True)
        with open("experiments/results.json", "w") as f:
            json.dump(results, f, indent=4)
