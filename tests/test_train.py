import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from churn_prediction.model.train import (
    QualityGateError,
    check_quality_gate,
    evaluate_predictions,
    main,
    select_threshold,
    train_model,
)
from churn_prediction.paths import RAW_DATA_PATH


def test_select_threshold_returns_lowest_f1_maximizing_threshold():
    # F1 is 0.8 for every threshold in [0.21, 0.55] and lower elsewhere,
    # so the lowest grid point of that plateau must win.
    y_true = np.array([0, 0, 0, 1, 1])
    y_prob = np.array([0.05, 0.20, 0.60, 0.55, 0.95])

    assert select_threshold(y_true, y_prob) == 0.21


def test_evaluate_predictions_reports_metrics_at_threshold():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.4, 0.8])

    metrics = evaluate_predictions(y_true, y_prob, threshold=0.5)

    assert metrics == pytest.approx(
        {
            "roc_auc": 0.75,
            "average_precision": 5 / 6,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
        }
    )


def test_quality_gate_rejects_auc_below_minimum():
    with pytest.raises(QualityGateError):
        check_quality_gate({"roc_auc": 0.79}, min_roc_auc=0.80)


def test_quality_gate_accepts_auc_at_minimum():
    check_quality_gate({"roc_auc": 0.80}, min_roc_auc=0.80)


def test_train_model_writes_usable_artifact_and_metrics(tmp_path):
    train_model(
        raw_data_path=RAW_DATA_PATH,
        output_dir=tmp_path,
        min_test_roc_auc=0.80,
    )

    artifact = joblib.load(tmp_path / "churn_model.joblib")
    metrics = json.loads((tmp_path / "metrics.json").read_text())

    assert artifact["threshold"] == metrics["threshold"]
    assert 0.1 <= metrics["threshold"] <= 0.9
    assert artifact["metadata"]["model_version"] == metrics["model_version"]

    assert metrics["data"]["sha256"] == hashlib.sha256(
        RAW_DATA_PATH.read_bytes()
    ).hexdigest()
    assert metrics["data"]["n_train"] + metrics["data"]["n_test"] == 7043
    assert metrics["test"]["roc_auc"] > 0.80
    assert metrics["cv_oof"]["roc_auc"] > 0.80
    assert metrics["quality_gate"]["passed"] is True

    # Raw data has blank TotalCharges strings; the saved pipeline must
    # still score raw-shaped rows once they are cleaned by training.
    sample = pd.read_csv(RAW_DATA_PATH).head(3)
    sample["TotalCharges"] = pd.to_numeric(sample["TotalCharges"])
    features = sample.drop(columns=["customerID", "Churn"])
    probabilities = artifact["pipeline"].predict_proba(features)[:, 1]
    assert probabilities.shape == (3,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()


def test_train_model_validates_raw_data_before_writing(tmp_path):
    raw = pd.read_csv(RAW_DATA_PATH).head(200)
    raw.loc[1, "customerID"] = raw.loc[0, "customerID"]
    bad_raw_path = tmp_path / "bad.csv"
    raw.to_csv(bad_raw_path, index=False)
    output_dir = tmp_path / "out"

    with pytest.raises(ValueError, match="Duplicate customerID"):
        train_model(raw_data_path=bad_raw_path, output_dir=output_dir)

    assert not output_dir.exists() or not any(output_dir.iterdir())


def test_cli_exits_nonzero_and_writes_nothing_when_gate_fails(tmp_path):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "--raw-data",
                str(RAW_DATA_PATH),
                "--output-dir",
                str(tmp_path),
                "--min-test-roc-auc",
                "0.99",
            ]
        )

    assert exc_info.value.code == 1
    assert not any(tmp_path.iterdir())
