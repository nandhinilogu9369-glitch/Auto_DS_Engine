from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.metrics import root_mean_squared_error


class ModelZoo:
    def __init__(self, task):
        self.task = task
        self.metric_name = "accuracy" if task == "classification" else "rmse"

    def train_and_evaluate(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        if self.task == "classification":
            models = {
                "LogisticRegression": LogisticRegression(max_iter=1000),
                "DecisionTree": DecisionTreeClassifier(),
                "KNN": KNeighborsClassifier(n_neighbors=5),
                "GradientBoosting": GradientBoostingClassifier()
            }
        else:
            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTree": DecisionTreeRegressor(),
                "KNN": KNeighborsRegressor(n_neighbors=5),
                "GradientBoosting": GradientBoostingRegressor()
            }

        scores = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            if self.task == "classification":
                scores[name] = round(accuracy_score(y_test, preds), 4)
            else:
                from sklearn.metrics import root_mean_squared_error

                rmse = root_mean_squared_error(y_test, preds)

                scores[name] = round(rmse, 4)

        return scores
