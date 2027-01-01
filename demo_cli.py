import argparse
from pprint import pprint
from pathlib import Path

import pandas as pd

from core.explanation import generate_explanation
from core.model_recommender import recommend_models
from core.model_runner import run_baseline
from core.profiler import profile_dataset
from core.task_router import detect_task_type


def main(argv: list[str] | None = None) -> None:
    sample_path = Path(__file__).resolve().parent / "sample_data" / "motor_health_sample.csv"
    parser = argparse.ArgumentParser(description="Run the ModelMind-DS baseline demo.")
    parser.add_argument(
        "--data",
        type=Path,
        default=sample_path,
        help=f"CSV dataset to analyze (default: {sample_path})",
    )
    parser.add_argument(
        "--target",
        default="failure_status",
        help="Target column to predict, or 'None' for clustering (default: failure_status)",
    )
    args = parser.parse_args(argv)

    if not args.data.is_file():
        parser.error(f"dataset file not found: {args.data}")

    df = pd.read_csv(args.data)
    if df.empty:
        parser.error(f"dataset contains no data rows: {args.data}")

    target = None if args.target in ("", "None") else args.target
    if target is not None and target not in df.columns:
        parser.error(f"target column '{target}' not found in {args.data}")

    profile = profile_dataset(df)
    task = detect_task_type(df, target)
    recommendations = recommend_models(task)
    result = run_baseline(df, task, target)
    explanation = generate_explanation(task, recommendations, result)

    print("Dataset Profile:")
    pprint(profile, sort_dicts=False)
    print("\nDetected Task:", task)
    print("\nBaseline Result:")
    pprint(result, sort_dicts=False)
    print("\nExplanation:")
    print(explanation)


if __name__ == "__main__":
    main()
