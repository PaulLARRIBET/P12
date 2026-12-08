"""Tests of the training pipeline (train.py).

The end-to-end tests train on a 1,000-row sample of the dataset, to stay fast.
Run with: pytest
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest

import train

DATA = "data/final_dataset.csv"


@pytest.fixture(scope="module")
def sample_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "sample.csv"
    pd.read_csv(DATA).sample(1000, random_state=0).to_csv(path, index=False)
    return path


# ---------- Steps ----------

def test_load_data():
    df = train.load_data(DATA)
    assert list(df.columns) == train.CAT_COLS + train.NUM_COLS + [train.TARGET]
    assert len(df) > 10_000


def test_load_data_rejects_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.read_csv(DATA).drop(columns="Item").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        train.load_data(path)


def test_load_data_rejects_missing_values(tmp_path):
    path = tmp_path / "bad.csv"
    df = pd.read_csv(DATA)
    df.loc[0, "Pesticides_(tons)"] = None
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing values"):
        train.load_data(path)


def test_within_20pct():
    y_true = np.array([10.0, 10.0, 10.0, 10.0])
    y_pred = np.array([10.0, 11.9, 8.1, 13.0])  # errors: 0 %, 19 %, 19 %, 30 %
    assert train.within_20pct(y_true, y_pred) == 0.75


def test_quality_gate():
    good = {"r2": 0.95, "within_20pct": 0.72}
    assert train.quality_gate(good, min_r2=0.9, min_within_20pct=0.65) == []

    bad = {"r2": 0.80, "within_20pct": 0.50}
    failures = train.quality_gate(bad, min_r2=0.9, min_within_20pct=0.65)
    assert len(failures) == 2


def test_pipeline_structure_expected_by_the_api():
    """main.py reads the encoder categories from the 'preprocessor' step."""
    pipeline = train.build_pipeline()
    assert list(pipeline.named_steps) == ["preprocessor", "model"]
    assert pipeline.named_steps["model"].random_state == train.SEED
    assert pipeline.named_steps["model"].get_params()["n_estimators"] == train.BEST_PARAMS["n_estimators"]


# ---------- End to end ----------

def test_training_exports_model_and_metrics(sample_csv, tmp_path):
    code = train.main(["--data", str(sample_csv), "--output-dir", str(tmp_path),
                       "--min-r2", "0", "--min-within-20pct", "0"])
    assert code == 0

    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["quality_gate"]["passed"] is True
    assert set(report["test_metrics"]) == {"r2", "mae", "rmse", "within_20pct"}
    assert report["data"]["rows"] == 1000

    model = joblib.load(tmp_path / "model.joblib")
    X = pd.read_csv(sample_csv).drop(columns=train.TARGET).head(5)
    assert (model.predict(X) > 0).all()
    encoder = model.named_steps["preprocessor"].named_transformers_["cat"]
    assert "Wheat" in encoder.categories_[1]


def test_training_is_reproducible(sample_csv, tmp_path):
    for run in ("a", "b"):
        assert train.main(["--data", str(sample_csv), "--output-dir", str(tmp_path / run),
                           "--min-r2", "0", "--min-within-20pct", "0"]) == 0
    a = json.loads((tmp_path / "a" / "metrics.json").read_text())["test_metrics"]
    b = json.loads((tmp_path / "b" / "metrics.json").read_text())["test_metrics"]
    assert a == b


def test_quality_gate_blocks_export(sample_csv, tmp_path):
    code = train.main(["--data", str(sample_csv), "--output-dir", str(tmp_path), "--min-r2", "1.01"])
    assert code == 1
    assert not (tmp_path / "model.joblib").exists()
    report = json.loads((tmp_path / "metrics.json").read_text())
    assert report["quality_gate"]["passed"] is False
