"""
train_model.py

Train RandomForest model on Iris dataset
Save model as iris_model.pkl

Usage:
    python train_model.py
"""

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def main():
    iris = load_iris()

    df = pd.DataFrame(
        iris.data,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"]
    )
    df["species"] = [iris.target_names[t] for t in iris.target]

    X = df.drop(columns=["species"])
    y = df["species"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        ))
    ])

    pipeline.fit(X, y)

    accuracy = pipeline.score(X, y)
    print(f"Training Accuracy: {accuracy:.4f}")

    joblib.dump(pipeline, "iris_model.pkl")
    print("Model saved as iris_model.pkl")

if __name__ == "__main__":
    main()
