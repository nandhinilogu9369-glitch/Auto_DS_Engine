MODEL_REGISTRY = {
    "LogisticRegression": {
        "type": "linear",
        "strengths": ["interpretability"],
        "weaknesses": ["non-linear patterns"]
    },
    "DecisionTree": {
        "type": "tree",
        "strengths": ["non-linear splits"],
        "weaknesses": ["overfitting"]
    },
    "KNN": {
        "type": "instance-based",
        "strengths": ["local patterns"],
        "weaknesses": ["slow inference"]
    },
    "GradientBoosting": {
        "type": "ensemble",
        "strengths": ["bias reduction"],
        "weaknesses": ["training cost"]
    }
}
