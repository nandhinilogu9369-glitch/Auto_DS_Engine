import os
import json
from engine.profiler.data_profiler import DataProfiler
from engine.features.feature_engineering import FeatureEngineer
from engine.models.model_zoo import ModelZoo



class Pipeline:
    def __init__(self, data_path, target, task):
        self.data_path = data_path
        self.target = target
        self.task = task

    def run(self):
        # ---------------------------------
        # Ensure experiment directory exists
        # ---------------------------------
        os.makedirs("experiments", exist_ok=True)

        # ---------------------------------
        # 1. Data Profiling
        # ---------------------------------
        profiler = DataProfiler(self.data_path)
        df = profiler.profile()

        # ---------------------------------
        # 2. Feature Engineering
        # ---------------------------------
        fe = FeatureEngineer()
        X, y = fe.transform(df, self.target, self.task)

        # ---------------------------------
        # 3. Model Training & Evaluation
        # ---------------------------------
        zoo = ModelZoo(self.task)
        results = zoo.train_and_evaluate(X, y)

        # ---------------------------------
        # 4. Best Model Selection
        # ---------------------------------
        if self.task == "classification":
            best_model = max(results, key=results.get)
        else:
            best_model = min(results, key=results.get)

        # ---------------------------------
        # 5. Result Packaging
        # ---------------------------------
        output = {
            "task": self.task,
            "metric_used": zoo.metric_name,
            "models_tested": results,
            "best_model": best_model,
            "best_score": results[best_model]
        }

        # ---------------------------------
        # 6. Console Output
        # ---------------------------------
        print("✅ Auto-DS Pipeline Completed")
        print(output)

        # ---------------------------------
        # 7. Task-specific Experiment Logging
        # ---------------------------------
        result_file = f"experiments/results_{self.task}.json"
        with open(result_file, "w") as f:
            json.dump(output, f, indent=4)

        return output
