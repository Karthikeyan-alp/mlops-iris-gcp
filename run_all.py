"""
================================================================
MLOps Pipeline - COMPLETE Development & Deployment (Single File)
================================================================
This single file runs the ENTIRE MLOps pipeline end-to-end:

  1. Data Preparation      - Load Iris, split, save CSV, upload to GCS
  2. Model Training        - Train RandomForest, save PKL, upload to GCS
  3. Model Evaluation      - Test accuracy, save metrics, upload to GCS
  4. Experiment Tracking   - MLflow: compare RF vs LR vs SVM
  5. REST API Serving      - Flask API with /predict (loads model from GCS)
  6. GCP Deployment        - Deploy to App Engine (no Docker)
  7. Cleanup               - Delete all GCP resources

Usage:
  python run_all.py                     # Run steps 1-4 (develop locally)
  python run_all.py --serve             # Run steps 1-5 (start API locally)
  python run_all.py --deploy            # Run steps 1-6 (deploy to GCP)
  python run_all.py --cleanup           # Run step 7 only (delete everything)
  python run_all.py --full              # Run steps 1-6 (everything)
================================================================
"""

import os
import sys
import json
import argparse
import subprocess
import warnings

warnings.filterwarnings("ignore")

# ================================================================
# CONFIGURATION
# ================================================================
CONFIG = {
    "gcp_project_id": "mlops-469505",
    "gcp_region": "us-central1",
    "gcp_bucket": "mlops-iris-bucket-469505",
    "service_name": "iris-prediction-api",
    "test_size": 0.2,
    "random_state": 42,
    "model_save_path": "model/artifacts/iris_model.pkl",
    "metrics_save_path": "model/artifacts/metrics.json",
    "train_data_path": "data/processed/train.csv",
    "test_data_path": "data/processed/test.csv",
    "api_host": "0.0.0.0",
    "api_port": 8080,
}


# ================================================================
# GCS (Google Cloud Storage) HELPERS
# ================================================================
def get_gcs_client():
    """Get a GCS client (returns None if not available)."""
    try:
        from google.cloud import storage
        return storage.Client(project=CONFIG["gcp_project_id"])
    except Exception as e:
        print(f"  [GCS] Could not connect: {e}")
        return None


def upload_to_gcs(local_path, gcs_path):
    """Upload a local file to GCS bucket."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["gcp_bucket"])
        blob = bucket.blob(gcs_path)
        blob.upload_from_filename(local_path)
        print(f"  [GCS] Uploaded: gs://{CONFIG['gcp_bucket']}/{gcs_path}")
        return True
    except Exception as e:
        print(f"  [GCS] Upload failed for {local_path}: {e}")
        return False


def download_from_gcs(gcs_path, local_path):
    """Download a file from GCS bucket to local path."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["gcp_bucket"])
        blob = bucket.blob(gcs_path)
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        blob.download_to_filename(local_path)
        print(f"  [GCS] Downloaded: gs://{CONFIG['gcp_bucket']}/{gcs_path}")
        return True
    except Exception as e:
        print(f"  [GCS] Download failed for {gcs_path}: {e}")
        return False


def ensure_gcs_bucket():
    """Create GCS bucket if it doesn't exist."""
    client = get_gcs_client()
    if not client:
        return False
    try:
        bucket = client.bucket(CONFIG["gcp_bucket"])
        if not bucket.exists():
            bucket = client.create_bucket(
                CONFIG["gcp_bucket"], location=CONFIG["gcp_region"]
            )
            print(f"  [GCS] Created bucket: gs://{CONFIG['gcp_bucket']}")
        else:
            print(f"  [GCS] Bucket exists: gs://{CONFIG['gcp_bucket']}")
        return True
    except Exception as e:
        print(f"  [GCS] Bucket setup failed: {e}")
        return False


def load_data(dataset="both"):
    """Load train/test data from local files or GCS bucket.
    dataset: 'train', 'test', or 'both'
    Returns DataFrame(s) - single or tuple.
    """
    import pandas as pd

    paths = {
        "train": (CONFIG["train_data_path"], "data/train.csv"),
        "test": (CONFIG["test_data_path"], "data/test.csv"),
    }

    def _load(name):
        local_path, gcs_path = paths[name]
        if os.path.exists(local_path):
            print(f"  [Data] Loaded {name} from local: {local_path}")
            return pd.read_csv(local_path)
        # Download from GCS
        print(f"  [Data] Local {name} not found, downloading from GCS...")
        if download_from_gcs(gcs_path, local_path):
            print(f"  [Data] Loaded {name} from GCS bucket")
            return pd.read_csv(local_path)
        raise FileNotFoundError(
            f"  {name} data not found locally or in GCS bucket. Run step 1 first."
        )

    if dataset == "both":
        return _load("train"), _load("test")
    return _load(dataset)


def load_model():
    """Load trained model from local file or GCS bucket."""
    import joblib
    model_path = CONFIG["model_save_path"]
    if os.path.exists(model_path):
        print(f"  [Model] Loaded from local: {model_path}")
        return joblib.load(model_path)
    # Download from GCS
    print(f"  [Model] Local not found, downloading from GCS...")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    if download_from_gcs("models/iris_model.pkl", model_path):
        print(f"  [Model] Loaded from GCS bucket")
        return joblib.load(model_path)
    raise FileNotFoundError(
        "  Model not found locally or in GCS bucket. Run step 2 first."
    )


def print_banner(step_num, title):
    """Print a formatted step banner."""
    print(f"\n{'='*60}")
    print(f"  STEP {step_num}: {title}")
    print(f"{'='*60}\n")


def print_header():
    """Print the main header."""
    print("""
    ==================================================
    |  MLOps Pipeline - Development & Deployment     |
    |  Iris Classification on Google Cloud Platform   |
    ==================================================
    """)


# ================================================================
# STEP 1: DATA PREPARATION
# ================================================================
def step1_prepare_data():
    """Load Iris dataset, split into train/test, save as CSV."""
    print_banner(1, "DATA PREPARATION")

    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    # Load Iris dataset
    iris = load_iris()
    df = pd.DataFrame(
        data=iris.data,
        columns=["sepal_length", "sepal_width", "petal_length", "petal_width"],
    )
    df["species"] = [iris.target_names[t] for t in iris.target]

    print(f"  Loaded Iris dataset: {df.shape[0]} samples, {df.shape[1]} columns")
    print(f"  Features: {list(df.columns[:4])}")
    print(f"  Classes:  {list(df['species'].unique())}")
    print(f"  Distribution:\n{df['species'].value_counts().to_string()}\n")

    # Stratified train/test split
    train_df, test_df = train_test_split(
        df,
        test_size=CONFIG["test_size"],
        random_state=CONFIG["random_state"],
        stratify=df["species"],
    )

    print(f"  Train set: {len(train_df)} samples")
    print(f"  Test set:  {len(test_df)} samples")

    # Save to CSV
    os.makedirs("data/processed", exist_ok=True)
    train_df.to_csv(CONFIG["train_data_path"], index=False)
    test_df.to_csv(CONFIG["test_data_path"], index=False)

    print(f"  Saved: {CONFIG['train_data_path']}")
    print(f"  Saved: {CONFIG['test_data_path']}")

    # Upload to GCS
    ensure_gcs_bucket()
    upload_to_gcs(CONFIG["train_data_path"], "data/train.csv")
    upload_to_gcs(CONFIG["test_data_path"], "data/test.csv")

    print("  [OK] Data preparation complete.")

    return train_df, test_df


# ================================================================
# STEP 2: MODEL TRAINING (PKL)
# ================================================================
def step2_train_model(train_df=None):
    """Train a RandomForest model and save as PKL."""
    print_banner(2, "MODEL TRAINING (save as PKL)")

    import joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Load data from GCS if not provided
    if train_df is None:
        train_df = load_data("train")

    X_train = train_df.drop(columns=["species"])
    y_train = train_df["species"]

    # Build pipeline: StandardScaler -> RandomForest
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=CONFIG["random_state"],
        )),
    ])

    print("  Pipeline: StandardScaler -> RandomForestClassifier")
    print("  Hyperparameters:")
    print("    n_estimators=100, max_depth=5, random_state=42")
    print(f"  Training on {len(X_train)} samples...")

    pipeline.fit(X_train, y_train)

    train_accuracy = pipeline.score(X_train, y_train)
    print(f"  Training accuracy: {train_accuracy:.4f}")

    # Save as PKL
    os.makedirs("model/artifacts", exist_ok=True)
    joblib.dump(pipeline, CONFIG["model_save_path"])

    file_size = os.path.getsize(CONFIG["model_save_path"]) / 1024
    print(f"  Model saved: {CONFIG['model_save_path']} ({file_size:.1f} KB)")

    # Upload to GCS
    upload_to_gcs(CONFIG["model_save_path"], "models/iris_model.pkl")

    print("  [OK] Model training complete.")

    return pipeline


# ================================================================
# STEP 3: MODEL EVALUATION
# ================================================================
def step3_evaluate_model(model=None, test_df=None):
    """Evaluate the model on the test set."""
    print_banner(3, "MODEL EVALUATION")

    from sklearn.metrics import (
        accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        classification_report,
        confusion_matrix,
    )

    # Load model/data from GCS if not provided
    if model is None:
        model = load_model()
    if test_df is None:
        test_df = load_data("test")

    X_test = test_df.drop(columns=["species"])
    y_test = test_df["species"]
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_weighted": round(precision_score(y_test, y_pred, average="weighted"), 4),
        "recall_weighted": round(recall_score(y_test, y_pred, average="weighted"), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
    }

    # Print classification report
    print("  Classification Report:")
    print("  " + "-" * 55)
    for line in classification_report(y_test, y_pred).split("\n"):
        print(f"  {line}")

    print("  Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    labels = sorted(y_test.unique())
    print(f"  {'':>15} {'  '.join(f'{l:>10}' for l in labels)}")
    for i, label in enumerate(labels):
        print(f"  {label:>15} {'  '.join(f'{v:>10}' for v in cm[i])}")

    print(f"\n  Summary:")
    print(f"    Accuracy:  {metrics['accuracy']}")
    print(f"    Precision: {metrics['precision_weighted']}")
    print(f"    Recall:    {metrics['recall_weighted']}")
    print(f"    F1 Score:  {metrics['f1_weighted']}")

    # Save metrics
    with open(CONFIG["metrics_save_path"], "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\n  Metrics saved: {CONFIG['metrics_save_path']}")

    # Upload to GCS
    upload_to_gcs(CONFIG["metrics_save_path"], "models/metrics.json")

    print("  [OK] Evaluation complete.")

    return metrics


# ================================================================
# STEP 4: EXPERIMENT TRACKING (MLflow)
# ================================================================
def step4_experiment_tracking(train_df=None, test_df=None):
    """Compare 3 algorithms using MLflow experiment tracking."""
    print_banner(4, "EXPERIMENT TRACKING (MLflow)")

    try:
        import mlflow
        import mlflow.sklearn
    except ImportError:
        print("  [SKIP] MLflow not installed. Skipping experiment tracking.")
        print("  Install with: pip install mlflow setuptools<81")
        return None

    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import cross_val_score

    # Load data from GCS if not provided
    if train_df is None or test_df is None:
        train_df, test_df = load_data("both")

    X_train = train_df.drop(columns=["species"])
    y_train = train_df["species"]
    X_test = test_df.drop(columns=["species"])
    y_test = test_df["species"]

    # Setup MLflow (tracking metadata local, artifacts on GCS)
    mlflow.set_tracking_uri("mlruns/")
    gcs_artifact_root = f"gs://{CONFIG['gcp_bucket']}/mlflow-artifacts"

    experiment = mlflow.get_experiment_by_name("iris-classification")
    if experiment is None:
        mlflow.create_experiment(
            "iris-classification", artifact_location=gcs_artifact_root
        )
        mlflow.set_experiment("iris-classification")
    else:
        mlflow.set_experiment("iris-classification")

    print("  MLflow tracking URI: mlruns/")
    print(f"  MLflow artifact store: {gcs_artifact_root}")
    print("  Experiment: iris-classification\n")

    # Define experiments
    experiments = [
        {
            "name": "random_forest",
            "classifier": RandomForestClassifier(
                n_estimators=100, max_depth=5, random_state=42
            ),
            "params": {"n_estimators": 100, "max_depth": 5},
        },
        {
            "name": "logistic_regression",
            "classifier": LogisticRegression(
                C=1.0, max_iter=200, random_state=42
            ),
            "params": {"C": 1.0, "max_iter": 200},
        },
        {
            "name": "svm",
            "classifier": SVC(C=1.0, kernel="rbf", random_state=42),
            "params": {"C": 1.0, "kernel": "rbf"},
        },
    ]

    results = []
    for exp in experiments:
        with mlflow.start_run(run_name=f"{exp['name']}_experiment"):
            # Log parameters
            mlflow.log_param("algorithm", exp["name"])
            for k, v in exp["params"].items():
                mlflow.log_param(k, v)

            # Build and train pipeline
            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", exp["classifier"]),
            ])
            pipeline.fit(X_train, y_train)

            # Evaluate
            train_acc = accuracy_score(y_train, pipeline.predict(X_train))
            test_acc = accuracy_score(y_test, pipeline.predict(X_test))
            test_f1 = f1_score(y_test, pipeline.predict(X_test), average="weighted")
            cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5)

            # Log metrics
            mlflow.log_metric("train_accuracy", train_acc)
            mlflow.log_metric("test_accuracy", test_acc)
            mlflow.log_metric("test_f1_weighted", test_f1)
            mlflow.log_metric("cv_mean_accuracy", cv_scores.mean())
            mlflow.log_metric("cv_std_accuracy", cv_scores.std())

            # Log model
            mlflow.sklearn.log_model(pipeline, "model")

            result = {
                "algorithm": exp["name"],
                "train_acc": round(train_acc, 4),
                "test_acc": round(test_acc, 4),
                "test_f1": round(test_f1, 4),
                "cv_mean": round(cv_scores.mean(), 4),
                "cv_std": round(cv_scores.std(), 4),
                "run_id": mlflow.active_run().info.run_id,
            }
            results.append(result)

            print(f"  {exp['name']:>25s}  |  test_acc={test_acc:.4f}  |  "
                  f"cv={cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    # Summary
    best = max(results, key=lambda x: x["test_acc"])
    print(f"\n  {'='*55}")
    print(f"  EXPERIMENT SUMMARY")
    print(f"  {'='*55}")
    print(f"  {'Algorithm':<25} {'Test Acc':>10} {'Test F1':>10} {'CV Mean':>10}")
    print(f"  {'-'*55}")
    for r in results:
        marker = " <-- BEST" if r["algorithm"] == best["algorithm"] else ""
        print(f"  {r['algorithm']:<25} {r['test_acc']:>10.4f} {r['test_f1']:>10.4f} "
              f"{r['cv_mean']:>10.4f}{marker}")
    print(f"\n  Best model: {best['algorithm']} (accuracy: {best['test_acc']})")
    print(f"  MLflow Run ID: {best['run_id']}")
    print(f"  GCS artifacts: gs://{CONFIG['gcp_bucket']}/mlflow-artifacts/")
    print(f"\n  View experiments: mlflow ui --port 5000")
    print(f"  Then open: http://localhost:5000")
    print("  [OK] Experiment tracking complete.")

    # Upload experiment summary to GCS
    summary = {
        "experiment": "iris-classification",
        "results": results,
        "best_model": best,
    }
    summary_path = "model/artifacts/experiment_summary.json"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    upload_to_gcs(summary_path, "mlflow-artifacts/experiment_summary.json")

    return results


# ================================================================
# STEP 5: MODEL SERVING (Flask REST API)
# ================================================================
def step5_serve_api():
    """Start the Flask REST API for predictions."""
    print_banner(5, "MODEL SERVING (Flask REST API)")

    import numpy as np
    from flask import Flask, request, jsonify

    app = Flask(__name__)

    # Load model from local or GCS
    model = load_model()

    @app.route("/", methods=["GET"])
    def home():
        return jsonify({
            "service": "Iris Classification API",
            "version": "1.0.0",
            "status": "healthy",
            "model_loaded": True,
            "endpoints": {
                "GET /": "API info",
                "GET /health": "Health check",
                "POST /predict": "Single prediction",
                "POST /predict/batch": "Batch predictions",
            },
        })

    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({"status": "healthy"}), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data"}), 400

        required = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400

        features = np.array([[data[f] for f in required]])
        prediction = model.predict(features)[0]
        return jsonify({"prediction": prediction, "input": data})

    @app.route("/predict/batch", methods=["POST"])
    def predict_batch():
        data = request.get_json()
        if not data or "instances" not in data:
            return jsonify({"error": "Provide 'instances' array"}), 400

        required = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        features = np.array([[inst[f] for f in required] for inst in data["instances"]])
        predictions = model.predict(features).tolist()
        return jsonify({"predictions": predictions, "count": len(predictions)})

    print(f"  Model loaded: {CONFIG['model_save_path']}")
    print(f"  Starting API server...")
    print(f"  URL: http://localhost:{CONFIG['api_port']}")
    print(f"")
    print(f"  Endpoints:")
    print(f"    GET  http://localhost:{CONFIG['api_port']}/")
    print(f"    GET  http://localhost:{CONFIG['api_port']}/health")
    print(f"    POST http://localhost:{CONFIG['api_port']}/predict")
    print(f"    POST http://localhost:{CONFIG['api_port']}/predict/batch")
    print(f"")
    print(f"  Test with:")
    print(f'    curl -X POST http://localhost:{CONFIG["api_port"]}/predict \\')
    print(f'      -H "Content-Type: application/json" \\')
    print(f'      -d \'{{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}}\'')
    print(f"")
    print(f"  Press Ctrl+C to stop the server.")
    print(f"{'='*60}")

    app.run(host=CONFIG["api_host"], port=CONFIG["api_port"], debug=False)


# ================================================================
# STEP 6: GCP DEPLOYMENT (App Engine - No Docker)
# ================================================================
def step6_deploy_to_gcp():
    """Deploy to Google App Engine (no Docker required)."""
    print_banner(6, "GCP DEPLOYMENT (App Engine)")

    project = CONFIG["gcp_project_id"]
    bucket = CONFIG["gcp_bucket"]

    def run(cmd, desc, stream=False):
        print(f"  {desc}...")
        if stream:
            result = subprocess.run(cmd, shell=True, timeout=600)
            return result.returncode == 0
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            error_msg = (result.stderr or result.stdout or "Unknown error").strip()
            print(f"  ERROR: {error_msg[:300]}")
            return False
        print(f"    Done.")
        return True

    # 6a. Check gcloud auth
    print("  [6a] Checking GCP authentication...")
    result = subprocess.run("gcloud auth list --format=value(account)",
                            shell=True, capture_output=True, text=True)
    account = result.stdout.strip().split("\n")[0] if result.stdout.strip() else None
    if not account:
        print("  ERROR: Not authenticated. Run: gcloud auth login")
        return False
    print(f"    Authenticated as: {account}")

    # 6b. Set project
    print(f"  [6b] Setting project to: {project}")
    run(f"gcloud config set project {project}", "Setting project")

    # 6c. Enable APIs
    print("  [6c] Enabling APIs...")
    run(f"gcloud services enable appengine.googleapis.com storage.googleapis.com "
        f"cloudbuild.googleapis.com --project={project}",
        "Enabling App Engine, Storage, and Cloud Build APIs")

    # 6d. Ensure GCS bucket has all artifacts
    print("  [6d] Syncing artifacts to GCS bucket...")
    ensure_gcs_bucket()
    upload_to_gcs(CONFIG["model_save_path"], "models/iris_model.pkl")
    upload_to_gcs(CONFIG["metrics_save_path"], "models/metrics.json")
    upload_to_gcs(CONFIG["train_data_path"], "data/train.csv")
    upload_to_gcs(CONFIG["test_data_path"], "data/test.csv")

    # 6e. Deploy to App Engine
    print("  [6e] Deploying to App Engine...")
    print("    This may take 3-5 minutes...")
    if not run(f"gcloud app deploy app.yaml --quiet --project={project} "
               f"--bucket=gs://{bucket}",
               "Deploying to App Engine", stream=True):
        return False

    # 6f. Get the service URL
    service_url = f"https://{project}.uc.r.appspot.com"

    # 6g. Health check
    print(f"\n  [6g] Running health check...")
    import urllib.request
    import time
    time.sleep(10)  # Wait for App Engine to warm up
    try:
        req = urllib.request.urlopen(f"{service_url}/health", timeout=30)
        health = json.loads(req.read().decode())
        print(f"    Health: {health}")
    except Exception as e:
        print(f"    Health check error: {e}")

    # Summary
    print(f"""
  {'='*55}
  DEPLOYMENT COMPLETE!
  {'='*55}
  Service URL:  {service_url}
  Project:      {project}
  GCS Bucket:   gs://{bucket}
  Runtime:      App Engine (Python 3.12, no Docker)

  GCS Bucket Contents:
    gs://{bucket}/models/iris_model.pkl
    gs://{bucket}/models/metrics.json
    gs://{bucket}/data/train.csv
    gs://{bucket}/data/test.csv

  Test it:
    curl {service_url}/health

    curl -X POST {service_url}/predict \\
      -H "Content-Type: application/json" \\
      -d '{{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}}'

  CI/CD (Cloud Build):
    Manual trigger:
      gcloud builds submit --config=cloudbuild.yaml --project={project}

    Auto trigger (on git push):
      1. Push code to GitHub/Cloud Source Repos
      2. Go to: https://console.cloud.google.com/cloud-build/triggers
      3. Create trigger -> Source: your repo -> Branch: main
      4. Config: cloudbuild.yaml
  {'='*55}
""")
    return True


# ================================================================
# STEP 7: CLEANUP (Kill All GCP Resources)
# ================================================================
def step7_cleanup(dry_run=False):
    """Delete ALL GCP resources and kill local processes."""
    print_banner(7, "CLEANUP (Kill All Resources)")

    project = CONFIG["gcp_project_id"]
    bucket = CONFIG["gcp_bucket"]
    tag = "DRY RUN - " if dry_run else ""

    def run(cmd, desc):
        print(f"  {tag}{desc}...")
        if dry_run:
            print(f"    [DRY RUN] Would execute: {cmd[:100]}...")
            return True
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=120)
        if result.returncode == 0:
            print(f"    Done.")
        else:
            err = result.stderr.strip().split("\n")[0][:80] if result.stderr else "Unknown"
            print(f"    Skipped: {err}")
        return result.returncode == 0

    if not dry_run:
        print("  WARNING: This will DELETE all GCP resources!")
        print("  Press Ctrl+C within 5 seconds to cancel.\n")
        import time
        time.sleep(5)

    # 7a. Stop App Engine versions
    print("  --- GCP Resources ---")
    run(f"gcloud app versions list --project={project} --format='value(version.id)' "
        f"| tail -n +2 | xargs -I {{}} gcloud app versions delete {{}} "
        f"--project={project} --quiet 2>/dev/null",
        "Stopping old App Engine versions")

    # 7b. Delete GCS bucket (data, models, metrics)
    run(f"gcloud storage rm --recursive gs://{bucket} --project={project}",
        f"Deleting GCS bucket: gs://{bucket}")
    run(f"gcloud storage rm --recursive gs://{project}_cloudbuild --project={project}",
        "Deleting Cloud Build source bucket")

    # 7c. Delete service account
    sa = f"mlops-iris-sa@{project}.iam.gserviceaccount.com"
    run(f"gcloud iam service-accounts delete {sa} --project={project} --quiet",
        "Deleting service account")

    # 7d. Disable APIs
    apis = [
        "appengine.googleapis.com",
        "storage.googleapis.com",
    ]
    for api in apis:
        run(f"gcloud services disable {api} --project={project} --force --quiet",
            f"Disabling {api}")

    # 7f. Kill local processes
    print("\n  --- Local Processes ---")
    if sys.platform == "win32":
        for port in [8080, 5000]:
            run(f'for /f "tokens=5" %a in (\'netstat -ano ^| findstr :{port}\') '
                f"do taskkill /F /PID %a 2>NUL",
                f"Killing process on port {port}")
    else:
        for port in [8080, 5000]:
            run(f"kill $(lsof -ti:{port}) 2>/dev/null",
                f"Killing process on port {port}")

    # 7g. Clean local files
    print("\n  --- Local Files ---")
    import shutil
    local_dirs = ["mlruns", "model/artifacts", "data/processed",
                  "__pycache__", ".pytest_cache"]
    for d in local_dirs:
        if os.path.exists(d):
            if dry_run:
                print(f"    [DRY RUN] Would delete: {d}/")
            else:
                shutil.rmtree(d, ignore_errors=True)
                print(f"    Deleted: {d}/")
        else:
            print(f"    Not found: {d}/ (skip)")

    print(f"""
  {'='*55}
  CLEANUP COMPLETE!
  {'='*55}
  All GCP resources have been removed.
  Local artifacts and processes have been cleaned.

  To delete the ENTIRE GCP project (nuclear option):
    gcloud projects delete {project}
  {'='*55}
""")


# ================================================================
# GUNICORN ENTRY POINT (for Docker / App Engine)
# ================================================================
# This creates the Flask app at module level so gunicorn can import it:
#   gunicorn --bind 0.0.0.0:8080 run_all:app

def create_app():
    """Create Flask app for gunicorn / production serving."""
    import numpy as np
    from flask import Flask, request, jsonify

    application = Flask(__name__)

    # Load model from local or GCS bucket
    _model = None
    try:
        _model = load_model()
    except FileNotFoundError as e:
        print(f"  [WARNING] {e}")

    @application.route("/", methods=["GET"])
    def home():
        return jsonify({
            "service": "Iris Classification API",
            "version": "1.0.0",
            "status": "healthy",
            "model_loaded": _model is not None,
            "gcs_bucket": f"gs://{CONFIG['gcp_bucket']}",
            "endpoints": {
                "GET /": "API info",
                "GET /health": "Health check",
                "GET /data/info": "Dataset info from GCS",
                "POST /predict": "Single prediction",
                "POST /predict/batch": "Batch predictions",
            },
        })

    @application.route("/health", methods=["GET"])
    def health():
        if _model is not None:
            return jsonify({"status": "healthy", "gcs_bucket": CONFIG["gcp_bucket"]}), 200
        return jsonify({"status": "unhealthy", "error": "Model not loaded"}), 503

    @application.route("/data/info", methods=["GET"])
    def data_info():
        """Show dataset info loaded from GCS bucket."""
        try:
            train_df = load_data("train")
            test_df = load_data("test")
            return jsonify({
                "gcs_bucket": f"gs://{CONFIG['gcp_bucket']}",
                "train": {
                    "source": "gs://" + CONFIG["gcp_bucket"] + "/data/train.csv",
                    "samples": len(train_df),
                    "features": list(train_df.columns),
                    "classes": sorted(train_df["species"].unique().tolist()),
                },
                "test": {
                    "source": "gs://" + CONFIG["gcp_bucket"] + "/data/test.csv",
                    "samples": len(test_df),
                    "features": list(test_df.columns),
                    "classes": sorted(test_df["species"].unique().tolist()),
                },
            })
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    @application.route("/predict", methods=["POST"])
    def predict():
        if _model is None:
            return jsonify({"error": "Model not loaded"}), 503
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data"}), 400
        required = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        missing = [f for f in required if f not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {missing}"}), 400
        features = np.array([[data[f] for f in required]])
        prediction = _model.predict(features)[0]
        return jsonify({"prediction": prediction, "input": data})

    @application.route("/predict/batch", methods=["POST"])
    def predict_batch():
        if _model is None:
            return jsonify({"error": "Model not loaded"}), 503
        data = request.get_json()
        if not data or "instances" not in data:
            return jsonify({"error": "Provide 'instances' array"}), 400
        required = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
        features = np.array([[inst[f] for f in required] for inst in data["instances"]])
        predictions = _model.predict(features).tolist()
        return jsonify({"predictions": predictions, "count": len(predictions)})

    return application


# Create app at module level for gunicorn: gunicorn run_all:app
app = create_app()


# ================================================================
# MAIN
# ================================================================
def main():
    print_header()

    parser = argparse.ArgumentParser(
        description="MLOps Pipeline - Complete Development & Deployment",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all.py                  Develop locally (data + train + eval + experiments)
  python run_all.py --serve          Start prediction API on localhost:8080
  python run_all.py --deploy         Deploy to GCP App Engine (no Docker)
  python run_all.py --full           Run everything including deployment
  python run_all.py --cleanup        Delete all GCP resources and local artifacts
  python run_all.py --cleanup-dry    Preview cleanup without deleting anything
        """,
    )
    parser.add_argument("--serve", action="store_true", help="Start Flask API locally")
    parser.add_argument("--deploy", action="store_true", help="Deploy to GCP App Engine")
    parser.add_argument("--full", action="store_true", help="Run all steps including deploy")
    parser.add_argument("--cleanup", action="store_true", help="Delete all GCP resources")
    parser.add_argument("--cleanup-dry", action="store_true", help="Preview cleanup (no changes)")
    args = parser.parse_args()

    # Handle cleanup separately
    if args.cleanup:
        step7_cleanup(dry_run=False)
        return

    if args.cleanup_dry:
        step7_cleanup(dry_run=True)
        return

    # ---- DEVELOPMENT PHASE ----
    # Step 1: Data Preparation
    train_df, test_df = step1_prepare_data()

    # Step 2: Model Training
    model = step2_train_model(train_df)

    # Step 3: Model Evaluation
    metrics = step3_evaluate_model(model, test_df)

    # Step 4: Experiment Tracking
    results = step4_experiment_tracking(train_df, test_df)

    # ---- DEPLOYMENT PHASE ----
    if args.deploy or args.full:
        # Step 6: Deploy to GCP
        step6_deploy_to_gcp()
    elif args.serve:
        # Step 5: Start local API
        step5_serve_api()
    else:
        # Print summary
        print(f"""
{'='*60}
  DEVELOPMENT COMPLETE - SUMMARY
{'='*60}
  Model:       {CONFIG['model_save_path']}
  Accuracy:    {metrics['accuracy']}
  F1 Score:    {metrics['f1_weighted']}
  Precision:   {metrics['precision_weighted']}
  Recall:      {metrics['recall_weighted']}

  Next steps:
    python run_all.py --serve          Start local API
    python run_all.py --deploy         Deploy to GCP App Engine
    python run_all.py --cleanup        Delete all GCP resources
{'='*60}
""")


if __name__ == "__main__":
    main()
