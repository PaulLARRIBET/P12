# Crop Yield Prediction

Predict agricultural crop yields (tons per hectare) from a country's climate and pesticide-use context, and recommend which crops are expected to yield the most.

The project has four parts:

1. **Data exploration and cleaning** (`data_exploration.ipynb`): builds a clean dataset from several country-level sources.
2. **Model training** (`model_training.ipynb`): compares several regression models with cross-validation, tunes the best one, and tracks every experiment with MLflow.
3. **REST API** (`main.py`): a FastAPI service that serves the trained model, packaged with Docker.
4. **Web app** (`frontend/app.py`): a Streamlit interface that queries the API and displays the results.

---

## Project structure

```
.
├── data/                     # Raw and cleaned datasets (not versioned, see "Data")
├── models/
│   └── model.joblib          # Trained pipeline loaded by the API
├── frontend/
│   ├── app.py                # Streamlit application
│   └── requirements.txt      # Front-end dependencies
├── data_exploration.ipynb    # Data inspection, cleaning, final dataset
├── model_training.ipynb      # Model comparison, tuning, MLflow tracking, export
├── main.py                   # FastAPI application
├── requirements.txt          # API dependencies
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

The `data/` folder is not versioned. Download the datasets and place the CSV files in `data/` before running the notebooks.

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

| Model | CV R² | CV MAE (t/ha) |
|---|---|---|
| **RandomForest** | **0.941** | 0.96 |
| HistGradientBoosting | 0.908 | 1.50 |
| DecisionTree | 0.902 | 1.17 |
| LinearRegression | 0.715 | 2.91 |
| Ridge | 0.714 | 2.90 |
| Lasso | 0.699 | 2.83 |

**Final model**: RandomForest with `n_estimators=300`, `max_depth=20`, `max_features=0.5`, `min_samples_leaf=1`.

| Metric (test set) | Value |
|---|---|
| R² | 0.947 |
| MAE | 0.90 t/ha |
| RMSE | 1.84 t/ha |

Tuning brought only a marginal gain over the default RandomForest (CV R² 0.944 vs 0.941). The default hyperparameters were already well suited to the problem.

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

Run `data_exploration.ipynb`, then `model_training.ipynb`. The last cell of the training notebook exports the model to `models/model.joblib`.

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

The image only contains the API code, its dependencies and `models/model.joblib`. It does not need MLflow or the datasets.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/predict` | Predicted yield for one crop in a given context |
| `POST` | `/recommend` | All crops, sorted by predicted yield (descending) |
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
- for a prediction, the predicted yield as a single figure;
- for a recommendation, a bar chart and a ranked table of all crops.

By default, the app calls the API at `http://localhost:8000`. To target another address, set `API_URL`:

```bash
API_URL=http://my-api-host:8000 uv run streamlit run frontend/app.py
```

---

## Limitations

- **Country-level data**: rainfall, temperature and pesticides are national yearly values. Local conditions, such as soil, irrigation or a specific region's climate, are not captured.
- **Pesticides** is the total amount used in the country across all crops. It is not a per-hectare dose.
- **Extrapolation**: a RandomForest cannot predict beyond the range of its training data (temperatures from about 1 to 30 °C, rainfall from 51 to 3,240 mm/year). Outside that range, the prediction stays at the nearest known values.
- **Recommendations** can include crops that a country has never grown in the dataset, for example tropical crops for France. These predictions are less reliable.
- **Country coverage**: only countries present in the training data can be queried.
