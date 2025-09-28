import os
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_PATH = os.path.join(ROOT, "data", "dataset.csv")
ARTIFACT_DIR = os.path.join(ROOT, "artifacts")
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def load_or_create_dataset():
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
        # expect last column to be target if a single file is used; adapt as needed
        return df
    # fallback: create iris dataset as CSV
    iris = load_iris(as_frame=True)
    df = iris.frame
    df.to_csv(DATA_PATH, index=False)
    return df

def main():
    df = load_or_create_dataset()
    # assume last column is target (if using iris, the target column is 'target')
    if "target" in df.columns:
        y = df["target"]
        X = df.drop(columns=["target"])
    else:
        y = df.iloc[:, -1]
        X = df.iloc[:, :-1]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    # hyperparameters
    C = 1.0
    max_iter = 200

    model = LogisticRegression(C=C, max_iter=max_iter, solver="lbfgs", multi_class="auto")
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    acc = float(accuracy_score(y_val, preds))

    # MLflow logging
    mlflow.set_experiment("mlops-capstone")
    with mlflow.start_run() as run:
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("C", C)
        mlflow.log_param("max_iter", max_iter)
        mlflow.log_metric("accuracy", acc)

        # save artifact
        model_path = os.path.join(ARTIFACT_DIR, "model.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path, artifact_path="model_files")

        # also log sklearn model (conventional)
        mlflow.sklearn.log_model(model, artifact_path="sklearn-model")

        print("MLflow run_id:", run.info.run_id)
        print("Accuracy:", acc)
        print("Saved model to:", model_path)

if __name__ == "__main__":
    main()
