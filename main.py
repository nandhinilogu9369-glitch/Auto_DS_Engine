import argparse
from engine.pipeline.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="Auto-DS Engine")
    parser.add_argument("--data", required=True, help="Path to dataset")
    parser.add_argument("--target", required=True, help="Target column")
    parser.add_argument("--task", choices=["classification", "regression"], required=True)

    args = parser.parse_args()

    Pipeline(
        data_path=args.data,
        target=args.target,
        task=args.task
    ).run()


if __name__ == "__main__":
    main()
