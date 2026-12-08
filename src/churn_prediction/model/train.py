"""Train the churn model end to end from the raw CSV.

raw CSV -> clean -> validate -> dev/test split -> OOF threshold on dev
-> fit on dev -> evaluate on hold-out test -> quality gate -> save.

Nothing is written unless validation and the quality gate both pass, so a
failed run (or Docker build) can never ship a bad model.
"""

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)

from churn_prediction.config import (
    CV_FOLDS,
    CV_RANDOM_STATE,
    ID_COLUMN,
    MIN_TEST_ROC_AUC,
    RANDOM_STATE,
    TARGET_COLUMN,
    TARGET_MAPPING,
    TEST_SIZE,
    THRESHOLD_GRID,
)
from churn_prediction.data.clean import clean_data
from churn_prediction.data.validate import validate_clean_data
from churn_prediction.model.pipeline import build_pipeline
from churn_prediction.paths import (
    ARTIFACTS_DIR,
    METRICS_NAME,
    MODEL_ARTIFACT_NAME,
    RAW_DATA_PATH,
)

logger = logging.getLogger(__name__)


class QualityGateError(RuntimeError):
    """Raised when a trained model is not good enough to ship."""


def select_threshold(y_true, y_prob) -> float:
    """Lowest threshold on THRESHOLD_GRID that maximizes F1."""
    start, stop, step = THRESHOLD_GRID
    grid = np.round(np.arange(start, stop + step / 2, step), 2)
    scores = [
        f1_score(y_true, (y_prob >= t).astype(int), zero_division=0)
        for t in grid
    ]
    return float(grid[int(np.argmax(scores))])


def evaluate_predictions(y_true, y_prob, threshold: float) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "average_precision": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def check_quality_gate(test_metrics: dict, min_roc_auc: float) -> None:
    if test_metrics["roc_auc"] < min_roc_auc:
        raise QualityGateError(
            f"Hold-out ROC-AUC {test_metrics['roc_auc']:.4f} is below "
            f"the minimum {min_roc_auc:.4f}; refusing to save the model."
        )


def _git_sha() -> str:
    if sha := os.environ.get("GIT_SHA"):
        return sha
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def load_training_data(raw_data_path: Path) -> pd.DataFrame:
    raw_df = pd.read_csv(raw_data_path)
    clean_df = clean_data(raw_df)
    validate_clean_data(raw_df, clean_df)
    return clean_df


def train_model(
    raw_data_path: Path = RAW_DATA_PATH,
    output_dir: Path = ARTIFACTS_DIR,
    min_test_roc_auc: float = MIN_TEST_ROC_AUC,
) -> dict:
    raw_data_path = Path(raw_data_path)
    output_dir = Path(output_dir)

    df = load_training_data(raw_data_path)
    X = df.drop(columns=[ID_COLUMN, TARGET_COLUMN])
    y = df[TARGET_COLUMN].map(TARGET_MAPPING)

    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=CV_RANDOM_STATE,
    )
    oof_prob = cross_val_predict(
        build_pipeline(),
        X_dev,
        y_dev,
        cv=cv,
        method="predict_proba",
    )[:, 1]
    threshold = select_threshold(y_dev, oof_prob)

    pipeline = build_pipeline().fit(X_dev, y_dev)
    test_prob = pipeline.predict_proba(X_test)[:, 1]

    cv_metrics = evaluate_predictions(y_dev, oof_prob, threshold)
    test_metrics = evaluate_predictions(y_test, test_prob, threshold)
    check_quality_gate(test_metrics, min_test_roc_auc)

    trained_at = datetime.now(timezone.utc)
    git_sha = _git_sha()
    report = {
        "model_version": f"{trained_at:%Y%m%dT%H%M%SZ}-{git_sha[:7]}",
        "trained_at": trained_at.isoformat(),
        "git_sha": git_sha,
        "data": {
            "file": raw_data_path.name,
            "sha256": hashlib.sha256(raw_data_path.read_bytes()).hexdigest(),
            "n_rows": len(df),
            "n_train": len(X_dev),
            "n_test": len(X_test),
            "churn_rate": float(y.mean()),
        },
        "threshold": threshold,
        "threshold_selection": (
            f"max F1 on {CV_FOLDS}-fold out-of-fold predictions of the dev set"
        ),
        "cv_oof": cv_metrics,
        "test": test_metrics,
        "quality_gate": {
            "metric": "test.roc_auc",
            "min": min_test_roc_auc,
            "passed": True,
        },
        "versions": {
            "python": platform.python_version(),
            "scikit-learn": sklearn.__version__,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": pipeline, "threshold": threshold, "metadata": report},
        output_dir / MODEL_ARTIFACT_NAME,
    )
    (output_dir / METRICS_NAME).write_text(json.dumps(report, indent=2))

    logger.info(
        "Saved model %s to %s (test ROC-AUC %.4f, threshold %.2f)",
        report["model_version"],
        output_dir,
        test_metrics["roc_auc"],
        threshold,
    )
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the churn model.")
    parser.add_argument("--raw-data", type=Path, default=RAW_DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument(
        "--min-test-roc-auc", type=float, default=MIN_TEST_ROC_AUC
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        report = train_model(
            raw_data_path=args.raw_data,
            output_dir=args.output_dir,
            min_test_roc_auc=args.min_test_roc_auc,
        )
    except QualityGateError as error:
        logger.error("%s", error)
        sys.exit(1)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
