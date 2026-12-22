"""Re-training model untuk MLflow Project (dijalankan oleh workflow CI)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

TARGET = "Churn"

parser = argparse.ArgumentParser()
parser.add_argument("--n_estimators", type=int, default=200)
parser.add_argument("--max_depth", type=int, default=10)
parser.add_argument("--min_samples_leaf", type=int, default=5)
parser.add_argument("--dataset", default="telco_churn_preprocessing")
args = parser.parse_args()

data_dir = Path(args.dataset)
train = pd.read_csv(data_dir / "train.csv")
test = pd.read_csv(data_dir / "test.csv")
X_train, y_train = train.drop(columns=TARGET), train[TARGET]
X_test, y_test = test.drop(columns=TARGET), test[TARGET]

# Run dibuat oleh `mlflow run`, start_run melanjutkan run tersebut.
with mlflow.start_run() as run:
    model = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        class_weight="balanced",
        random_state=42,
    ).fit(X_train, y_train)

    pred = model.predict(X_test)
    metrics = {
        "test_accuracy": accuracy_score(y_test, pred),
        "test_precision_churn": precision_score(y_test, pred),
        "test_recall_churn": recall_score(y_test, pred),
        "test_f1_churn": f1_score(y_test, pred),
        "test_roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }
    mlflow.log_metrics(metrics)
    mlflow.log_dict(
        classification_report(y_test, pred, output_dict=True),
        "classification_report.json",
    )
    figure = ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues").figure_
    mlflow.log_figure(figure, "test_confusion_matrix.png")
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=infer_signature(X_train, model.predict(X_train)),
        input_example=X_train.head(3),
    )
    print("Run ID:", run.info.run_id)
    print(json.dumps(metrics, indent=2))
