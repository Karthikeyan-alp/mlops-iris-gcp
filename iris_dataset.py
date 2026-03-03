"""
iris_dataset.py

Simple utility to:
  - Load Iris dataset
  - Show dataset info
  - Show first N rows
  - Show class distribution

Usage:
  python iris_dataset.py
  python iris_dataset.py --head 10
  python iris_dataset.py --stats
  python iris_dataset.py --save iris.csv
"""

import argparse
import pandas as pd
from sklearn.datasets import load_iris


def load_iris_dataset():
    """Load Iris dataset and return as Pandas DataFrame."""
    iris = load_iris()

    df = pd.DataFrame(
        data=iris.data,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    df["species"] = [iris.target_names[t] for t in iris.target]

    return df


def main():
    parser = argparse.ArgumentParser(description="Iris Dataset Utility")
    parser.add_argument("--head", type=int, help="Show first N rows")
    parser.add_argument("--stats", action="store_true", help="Show dataset statistics")
    parser.add_argument("--save", type=str, help="Save dataset to CSV file")
    args = parser.parse_args()

    df = load_iris_dataset()

    print("\nLoaded Iris Dataset")
    print("=" * 50)
    print(f"Samples : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")
    print(f"Features: {list(df.columns[:-1])}")
    print(f"Classes : {df['species'].unique().tolist()}")
    print("=" * 50)

    if args.head:
        print(f"\nFirst {args.head} rows:\n")
        print(df.head(args.head))

    if args.stats:
        print("\nStatistical Summary:\n")
        print(df.describe())

        print("\nClass Distribution:\n")
        print(df["species"].value_counts())

    if args.save:
        df.to_csv(args.save, index=False)
        print(f"\nDataset saved to: {args.save}")


if __name__ == "__main__":
    main()
