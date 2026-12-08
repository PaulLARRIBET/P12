"""Training pipeline: preprocessing -> training -> evaluation -> quality gate -> export.

Reproduces the final model of model_training.ipynb from data/final_dataset.csv,
so that it can run automatically (CI/CD) every time the data or the code changes.

Usage:
    python train.py                       # train with the tuned hyperparameters
    python train.py --tune                # re-run the grid search first (slower)
    python train.py --min-r2 0.92         # stricter quality gate
    python train.py --mlflow              # also log the run to MLflow (sqlite:///mlflow.db)

Outputs:
    models/model.joblib    trained pipeline (preprocessor + model), loaded by the API
    models/metrics.json    test metrics, hyperparameters and quality gate result

Exit code 1 if the model does not pass the quality gate: in CI, a model that got
worse is never built into the Docker image.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "Yield_(tons/ha)"
CAT_COLS = ["Area", "Item"]
NUM_COLS = ["Average_rainfall_(mm/year)", "Pesticides_(tons)", "Average_temperature_(°C)"]

# Best hyperparameters found by the grid search of model_training.ipynb
BEST_PARAMS = {"n_estimators": 300, "max_depth": 20, "max_features": 0.5, "min_samples_leaf": 1}

# Same grid as model_training.ipynb, used with --tune
PARAM_GRID = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [None, 20, 40],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": [1.0, 0.5, "sqrt"],
}

# Quality gate defaults (the current model reaches R² 0.947 and 71 % within 20 %)
MIN_R2 = 0.90
MIN_WITHIN_20PCT = 0.65


# ---------- Steps ----------

def load_data(path):
    """Load the cleaned dataset and check it has the expected columns and no missing values."""
    df = pd.read_csv(path)
    expected = CAT_COLS + NUM_COLS + [TARGET]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    if df[expected].isna().any().any():
        raise ValueError(f"{path} contains missing values")
    return df[expected]


def build_pipeline(**model_params):
    """Preprocessing (one-hot encoding + standardisation) and Random Forest in a single Pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ],
        verbose_feature_names_out=False,
    )
    params = {**BEST_PARAMS, **model_params}
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)),
    ])


def within_20pct(y_true, y_pred):
    """Business metric: share of predictions with an error below 20 % of the actual yield."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs(y_pred - y_true) <= 0.2 * np.abs(y_true)))


def evaluate(pipeline, X, y):
    y_pred = pipeline.predict(X)
    return {
        "r2": float(r2_score(y, y_pred)),
        "mae": float(mean_absolute_error(y, y_pred)),
        "rmse": float(root_mean_squared_error(y, y_pred)),
        "within_20pct": within_20pct(y, y_pred),
    }


def tune(X_train, y_train):
    """Grid search with 5-fold cross-validation, selection on mean R²."""
    grid = GridSearchCV(
        build_pipeline(n_jobs=1),
        PARAM_GRID,
        cv=KFold(n_splits=5, shuffle=True, random_state=SEED),
        scoring={"r2": "r2", "within_20pct": make_scorer(within_20pct)},
        refit="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    print(f"Grid search: best CV R² {grid.best_score_:.3f} with {best}")
    return best


def quality_gate(metrics, min_r2, min_within_20pct):
    """List of the failed checks (empty if the model can be deployed)."""
    failures = []
    if metrics["r2"] < min_r2:
        failures.append(f"test R² {metrics['r2']:.3f} < {min_r2}")
    if metrics["within_20pct"] < min_within_20pct:
        failures.append(f"within 20 % {metrics['within_20pct']:.1%} < {min_within_20pct:.0%}")
    return failures


def log_to_mlflow(params, train_metrics, test_metrics, passed, pipeline):
    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("crop_yield_training_pipeline")
    mlflow.set_experiment_tag(
        "mlflow.note.content",
        "Runs of the automated training pipeline (train.py): preprocessing, training with the tuned "
        "hyperparameters, evaluation on the test set and quality gate (tag quality_gate).",
    )
    with mlflow.start_run(run_name="train.py", description="Automated training pipeline (train.py)."):
        mlflow.set_tags({"stage": "training_pipeline", "quality_gate": "passed" if passed else "failed"})
        mlflow.log_params(params)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})
        mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
        mlflow.sklearn.log_model(pipeline, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"])


# ---------- Main ----------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/final_dataset.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--tune", action="store_true", help="run the grid search before training")
    parser.add_argument("--min-r2", type=float, default=MIN_R2)
    parser.add_argument("--min-within-20pct", type=float, default=MIN_WITHIN_20PCT)
    parser.add_argument("--mlflow", action="store_true", help="log the run to MLflow")
    args = parser.parse_args(argv)

    start = time.time()

    # 1. Data
    df = load_data(args.data)
    X, y = df.drop(columns=TARGET), df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Data: {len(df)} rows ({len(X_train)} train / {len(X_test)} test)")

    # 2. Hyperparameters
    params = tune(X_train, y_train) if args.tune else dict(BEST_PARAMS)

    # 3. Training (on all cores, then n_jobs=1 so that the saved model predicts like the notebook's)
    pipeline = build_pipeline(**params)
    pipeline.fit(X_train, y_train)
    pipeline.set_params(model__n_jobs=1)

    # 4. Evaluation
    train_metrics = evaluate(pipeline, X_train, y_train)
    test_metrics = evaluate(pipeline, X_test, y_test)
    print("Test:  " + ", ".join(f"{k} {v:.3f}" for k, v in test_metrics.items()))
    print(f"Train: r2 {train_metrics['r2']:.3f} (gap with test: {train_metrics['r2'] - test_metrics['r2']:.3f})")

    # 5. Quality gate
    failures = quality_gate(test_metrics, args.min_r2, args.min_within_20pct)
    passed = not failures

    # 6. Export
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data": {"path": args.data, "rows": len(df), "train_rows": len(X_train), "test_rows": len(X_test)},
        "scikit_learn_version": sklearn.__version__,
        "hyperparameters": params,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "quality_gate": {
            "min_r2": args.min_r2,
            "min_within_20pct": args.min_within_20pct,
            "passed": passed,
            "failures": failures,
        },
        "duration_s": round(time.time() - start, 1),
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    if args.mlflow:
        log_to_mlflow(params, train_metrics, test_metrics, passed, pipeline)

    if not passed:
        print("Quality gate FAILED: " + "; ".join(failures) + ". The model is not exported.")
        return 1

    joblib.dump(pipeline, out / "model.joblib", compress=3)
    print(f"Quality gate passed. Model exported to {out / 'model.joblib'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
