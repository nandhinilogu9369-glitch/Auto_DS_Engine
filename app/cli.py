import argparse
from engine.pipeline.pipeline import Pipeline

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--target", required=True)
    parser.add_argument("--task", choices=["classification", "regression"], required=True)
    args = parser.parse_args()

    pipe = Pipeline(args.data, args.target, args.task)
    pipe.run()
