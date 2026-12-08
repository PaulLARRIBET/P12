# Crop Yield Prediction

[![CI/CD](https://github.com/PaulLARRIBET/P12/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/PaulLARRIBET/P12/actions/workflows/ci-cd.yml)

Predict agricultural crop yields (tons per hectare) from a country's climate and pesticide-use context, and recommend which crops are expected to yield the most.

The project has six parts:

1. **Data exploration and cleaning** (`data_exploration.ipynb`): builds a clean dataset from several country-level sources.
2. **Model training** (`model_training.ipynb`): compares several regression models with cross-validation, tunes the best one, and tracks every experiment with MLflow. `train.py` turns the final training into an automated pipeline.
3. **REST API** (`main.py`): a FastAPI service that serves the trained model, packaged with Docker.
4. **Web app** (`frontend/app.py`): a Streamlit interface that queries the API and displays the results.
5. **Business report** (`report/rapport_metier.pdf`, in French): results and recommendations for a non-technical audience.
6. **CI/CD** (`.github/workflows/ci-cd.yml`): tests of the API and the web app, Docker build, publication of the image.

---

## Project structure

```
.
├── data/
│   └── final_dataset.csv     # Cleaned dataset (raw files not versioned, see "Data")
├── models/
│   ├── model.joblib          # Trained pipeline loaded by the API
│   └── metrics.json          # Test metrics and quality gate result of this model
├── frontend/
│   ├── app.py                # Streamlit application
│   └── requirements.txt      # Front-end dependencies
├── data_exploration.ipynb    # Data inspection, cleaning, final dataset
├── model_training.ipynb      # Model comparison, tuning, MLflow tracking, export
├── train.py                  # Automated training pipeline (used by the CI/CD)
├── main.py                   # FastAPI application
├── tests/
│   ├── test_api.py           # API tests (pytest)
│   ├── test_train.py         # Training pipeline tests (pytest)
│   └── test_frontend.py      # Streamlit app tests (pytest, fake API)
├── report/
│   ├── build_report.py       # Builds the business report from the model and the data
│   └── rapport_metier.pdf    # Business report (French)
├── docs/mlflow/              # MLflow screenshots (added to the report appendix)
├── .github/workflows/
│   └── ci-cd.yml             # CI/CD pipeline (GitHub Actions)
├── requirements.txt          # API dependencies
├── requirements-dev.txt      # API + test dependencies
├── Dockerfile                # API container image
└── pyproject.toml / uv.lock  # Development environment (uv)
```

---

## Data

The model is trained on country-level yearly data:

| File | Content |
|---|---|
| `yield_df.csv` | Crop yield per country, crop and year, merged with rainfall, pesticides and temperature |
| `rainfall.csv` | Average rainfall per country and year (mm/year) |
| `pesticides.csv` | Pesticides used per country and year (tons of active ingredients) |
| `temp.csv` | Average temperature per country and year (°C) |
| `crop_yield.csv` | Field-level crop data, analysed but **not used** (see below) |

The raw datasets are not versioned: download them and place the CSV files in `data/` before running the notebooks. Only the cleaned dataset, `data/final_dataset.csv`, is versioned: it is the source of truth for model training.

### Main cleaning steps

- **Rainfall**: `".."` placeholders converted to missing values. 25 countries have no rainfall data at all. The Bahamas were flagged because their rainfall value is constant over the whole period, which is unrealistic.
- **Temperature**: only years from 1985 onwards are kept. Before that date, many values are missing.
- **Duplicates in `yield_df`**: `temp.csv` holds several temperature readings per country and year (one per weather station or city). Merging on country and year duplicated each yield row once per reading, so more than half of the rows were duplicates. The rows are grouped by country, crop and year, and the temperatures are averaged. This brings the dataset from 28,242 to 13,130 rows.
- **Consistency check**: `yield_df` matches the rainfall and pesticides sources exactly.
- **Final dataset** (`data/final_dataset.csv`): yield converted from hg/ha to t/ha, `Year` dropped, columns renamed.

`crop_yield.csv` was **not used**. It has no country or year to join on, and its distributions look simulated: features follow perfectly uniform distributions, the mean yield is identical for every crop, and some yields are negative.

### Features

| Feature | Type |
|---|---|
| `Area` (country) | categorical, one-hot encoded |
| `Item` (crop, 10 crops) | categorical, one-hot encoded |
| `Average_rainfall_(mm/year)` | numeric, standardised |
| `Pesticides_(tons)` | numeric, standardised |
| `Average_temperature_(°C)` | numeric, standardised |

Target: `Yield_(tons/ha)`.

---

## Model

All models are trained in a scikit-learn `Pipeline` (preprocessing + model), so encoding and scaling are learned on the training data only.

**Method**
- 80 / 20 train / test split.
- Model comparison with **5-fold cross-validation** on the training set.
- **Grid search** on the best model, with 54 combinations and the same cross-validation.
- A **single final evaluation** on the held-out test set.

**Cross-validation results**

| Model | CV R² | CV MAE (t/ha) | CV within 20 % |
|---|---|---|---|
| **RandomForest** | **0.941** | 0.96 | 72 % |
| HistGradientBoosting | 0.908 | 1.50 | 48 % |
| DecisionTree | 0.902 | 1.17 | 68 % |
| LinearRegression | 0.715 | 2.91 | 26 % |
| Ridge | 0.714 | 2.90 | 27 % |
| Lasso | 0.699 | 2.83 | 27 % |

*Within 20 %* is the business metric: the share of predictions whose error is below 20 % of the actual yield.

**Final model**: RandomForest with `n_estimators=300`, `max_depth=20`, `max_features=0.5`, `min_samples_leaf=1`.

| Metric (test set) | Value |
|---|---|
| R² | 0.947 |
| MAE | 0.90 t/ha |
| RMSE | 1.84 t/ha |
| Within 20 % | 71 % |
| Train R² (overfitting check) | 0.989 |

Tuning brought only a marginal gain over the default RandomForest (CV R² 0.944 vs 0.941). The default hyperparameters were already well suited to the problem.

**Interpretation** (SHAP values, end of `model_training.ipynb`)

| Variable | Share of the global importance |
|---|---|
| Crop (`Item`) | 59 % |
| Pesticides | 13 % |
| Temperature | 13 % |
| Country (`Area`) | 8 % |
| Rainfall | 7 % |

The notebook also shows the effect of temperature and rainfall crop by crop, ranks the crops for typical climates, and ends with a business summary (reliability, key drivers, recommendations, limits) written for a non-specialist reader.

**MLflow experiments**: `crop_yield_model_comparison` (the 6 candidate models), `crop_yield_hyperparameter_tuning` (grid search, one child run per combination) and `crop_yield_training_pipeline` (runs of `train.py --mlflow`). Each experiment and every run have a description, and tags to filter them: `stage` (`model_comparison`, `hyperparameter_tuning`, `grid_search_candidate`), `selected` (`best_in_comparison`, `final_model`) and `conclusion` on the selected runs.

---

## Getting started

### Requirements

- Python 3.12
- [uv](https://docs.astral.sh/uv/)
- Docker (optional, to run the API in a container)

### Installation

```bash
git clone https://github.com/PaulLARRIBET/P12.git
cd P12
uv sync --group frontend
```

### Train the model

**Exploration and tuning**: run `data_exploration.ipynb`, then `model_training.ipynb`. The last cell of the training notebook exports the model to `models/model.joblib`.

**Automated training pipeline**: `train.py` reproduces the final model from `data/final_dataset.csv` in one command (same split, preprocessing, hyperparameters and seed as the notebook: the predictions are identical).

```bash
uv run python train.py                 # preprocessing -> training -> evaluation -> quality gate -> export
uv run python train.py --tune          # re-run the grid search first
uv run python train.py --mlflow        # also log the run to MLflow
```

| Step | What it does |
|---|---|
| 1. Data | Loads `data/final_dataset.csv`, checks the columns and the absence of missing values, 80 / 20 split (seed 42) |
| 2. Hyperparameters | Tuned values from the notebook's grid search, or a new grid search with `--tune` |
| 3. Training | Pipeline: one-hot encoding + standardisation + Random Forest |
| 4. Evaluation | R², MAE, RMSE and *within 20 %* on the train and test sets |
| 5. Quality gate | Test R² ≥ 0.90 and *within 20 %* ≥ 65 % (adjustable with `--min-r2` and `--min-within-20pct`) |
| 6. Export | `models/model.joblib` (only if the quality gate passed) and `models/metrics.json` |

If the quality gate fails, the script exits with code 1 and does not overwrite the model: in the CI/CD pipeline, a model that got worse is never deployed.

### MLflow tracking

Every run (parameters, metrics and model) is logged to a local SQLite database. To browse the runs:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open http://127.0.0.1:5000. On macOS, port 5000 may already be used by AirPlay Receiver. In that case, add `--port 5001`.

---

## API

### Run locally

```bash
uv run uvicorn main:app --reload
```

Interactive documentation: http://127.0.0.1:8000/docs

### Run with Docker

```bash
docker build -t crop-yield-api .
docker run -p 8000:8000 crop-yield-api
```

### Tests

| File | What is tested | Dependencies |
|---|---|---|
| `tests/test_api.py` | Every endpoint through FastAPI's `TestClient`, with the real trained model: valid requests, input validation (`422`), consistency between `/predict`, `/recommend` and `/explain`, SHAP additivity (base value + contributions = prediction) | `requirements-dev.txt` |
| `tests/test_train.py` | The training pipeline on a sample of the data: data checks, business metric, quality gate (pass and block), exported files, reproducibility, pipeline structure expected by the API | `requirements-dev.txt` |
| `tests/test_frontend.py` | The Streamlit app through `streamlit.testing`, with a fake API: form widgets, requests sent to the API, displayed results (figure, explanation chart, bar chart, table), API errors and unreachable API | `frontend/requirements.txt` + `pytest` |

```bash
uv run --group frontend pytest
```

Or, without uv: `pip install -r requirements-dev.txt -r frontend/requirements.txt`, then `pytest`.

Each test file is skipped when its dependencies are not installed.

### CI/CD

[![CI/CD](https://github.com/PaulLARRIBET/P12/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/PaulLARRIBET/P12/actions/workflows/ci-cd.yml)

The pipeline is defined in [.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) and runs on GitHub Actions.

```mermaid
flowchart LR
    A[Push / pull request<br>on main] --> B[API & training tests<br>pytest]
    A --> C[Front-end tests<br>pytest]
    B --> T[Train & evaluate<br>train.py + quality gate]
    T -->|model.joblib| D[Docker build<br>+ smoke test]
    C --> D
    D -->|push on main only| E[Publish image<br>to GHCR]
```

**Triggers**

| Event | Jobs run |
|---|---|
| Push to `main` | All jobs, including the publication of the image |
| Pull request to `main` | Tests and Docker build only: nothing is published |
| Manual (*Run workflow* button in the Actions tab) | Tests and Docker build |

**Jobs**

1. **API & training tests**: installs `requirements-dev.txt` and runs `tests/test_api.py` and `tests/test_train.py`.
2. **Front-end tests**: installs `frontend/requirements.txt` and runs `tests/test_frontend.py`. Runs in parallel with the API tests.
3. **Train & evaluate** (MLOps): installs the API dependencies (same scikit-learn as the image) and runs `train.py`: preprocessing, training, evaluation and quality gate. The test metrics are shown in the run summary, and the model and `metrics.json` are kept as a downloadable artifact (30 days). If the quality gate fails, the pipeline stops here.
4. **Docker build & smoke test**: builds the API image **with the model trained in step 3**, starts the container and checks that `/health` reports the model as loaded and that `/explain` answers. The container logs are always printed, to help debugging.
5. **Publish**: pushes the image (with the model trained in step 3) to GitHub Container Registry as `ghcr.io/paullarribet/crop-yield-api:latest` and `:<commit sha>`.

A job runs only if the jobs it depends on succeeded: a failing test or a model below the quality gate blocks the build, and a failing build blocks the publication. Any change to the data (`data/final_dataset.csv`) or to the training code is therefore retrained, evaluated and deployed automatically. Any failing command (test, `docker build`, `curl -f`) makes its job fail.

**Secrets**: no secret is stored in the repository. The publication uses the `GITHUB_TOKEN` that GitHub Actions provides automatically for each run, with the `packages: write` permission given to the publish job only.

**Notifications**: when a run fails, GitHub emails the person who triggered it (default setting, in *Settings → Notifications → Actions* of the GitHub account). The status of the last run on `main` is shown by the badge above.

**Run the published image**

```bash
docker run -p 8000:8000 ghcr.io/paullarribet/crop-yield-api:latest
```

The package is private by default. Until it is made public (package settings on GitHub), log in first with `docker login ghcr.io`.

The image only contains the API code, its dependencies and `models/model.joblib`. It does not need MLflow or the datasets.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Predicted yield for one crop in a given context |
| `POST` | `/recommend` | All crops, sorted by predicted yield (descending) |
| `POST` | `/explain` | Local explanation of one prediction (SHAP values per variable) |
| `GET` | `/options` | Countries and crops known by the model |
| `GET` | `/health` | API status |

**`POST /predict`**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"area": "France", "item": "Maize", "rainfall_mm": 867, "pesticides_tons": 97701, "temperature_c": 11.96}'
```

```json
{"item": "Maize", "predicted_yield_tons_per_ha": 7.4816}
```

**`POST /recommend`**

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"area": "France", "rainfall_mm": 867, "pesticides_tons": 97701, "temperature_c": 11.96}'
```

```json
{
  "area": "France",
  "recommendations": [
    {"item": "Potatoes", "predicted_yield_tons_per_ha": 32.4215},
    {"item": "Sweet potatoes", "predicted_yield_tons_per_ha": 16.758},
    ...
  ]
}
```

**`POST /explain`**

Same input as `/predict`. The SHAP values are computed with `shap.TreeExplainer` on the Random Forest; the values of the one-hot encoded columns are summed back to their original variable (`Area`, `Item`). `base_value` (the model's average prediction) plus the sum of the contributions equals the predicted yield.

```bash
curl -X POST http://localhost:8000/explain \
  -H "Content-Type: application/json" \
  -d '{"area": "France", "item": "Wheat", "rainfall_mm": 867, "pesticides_tons": 75000, "temperature_c": 12.5}'
```

```json
{
  "item": "Wheat",
  "base_value": 7.139,
  "predicted_yield_tons_per_ha": 6.6169,
  "contributions": [
    {"feature": "Area", "value": "France", "contribution": 0.2568},
    {"feature": "Item", "value": "Wheat", "contribution": -5.3454},
    {"feature": "Average_rainfall_(mm/year)", "value": 867.0, "contribution": 0.9981},
    {"feature": "Pesticides_(tons)", "value": 75000.0, "contribution": 1.7029},
    {"feature": "Average_temperature_(°C)", "value": 12.5, "contribution": 1.8655}
  ]
}
```

A country or crop unknown to the model returns a `422` error that lists the accepted values.

---

## Web app

The Streamlit app holds no Machine Learning logic: it only calls the API. Start the API first, then run:

```bash
uv run streamlit run frontend/app.py
```

The app opens at http://localhost:8501. It provides:

- a **Prediction** / **Recommendation** mode selector;
- a country dropdown and, in Prediction mode, a crop dropdown;
- sliders for temperature and rainfall, and an input field for pesticides;
- for a prediction, the predicted yield as a single figure and its **local explanation**: a waterfall chart showing how each variable pushes the yield up or down from the model's average prediction (SHAP values from `/explain`);
- for a recommendation, a bar chart and a ranked table of all crops.

By default, the app calls the API at `http://localhost:8000`. To target another address, set `API_URL`:

```bash
API_URL=http://my-api-host:8000 uv run streamlit run frontend/app.py
```

---

## Business report

[`report/rapport_metier.pdf`](report/rapport_metier.pdf) presents the project to a non-technical audience, in French: objectives, data and merge strategy, model comparison and reliability, key drivers of the yield, recommendations by climate, automation pipeline, limits. Its figures are recomputed from `models/model.joblib` and `data/final_dataset.csv`, and the MLflow screenshots placed in `docs/mlflow/` are added in the appendix. To rebuild it:

```bash
uv run --group report python report/build_report.py
```

---

## Limitations

- **Country-level data**: rainfall, temperature and pesticides are national yearly values. Local conditions, such as soil, irrigation or a specific region's climate, are not captured.
- **Pesticides** is the total amount used in the country across all crops. It is not a per-hectare dose.
- **Extrapolation**: a RandomForest cannot predict beyond the range of its training data (temperatures from about 1 to 30 °C, rainfall from 51 to 3,240 mm/year). Outside that range, the prediction stays at the nearest known values.
- **Recommendations** can include crops that a country has never grown in the dataset, for example tropical crops for France. These predictions are less reliable.
- **Country coverage**: only countries present in the training data can be queried.
