"""Crop yield prediction API.

Endpoints:
- POST /predict   : predicted yield for one crop in a given context
- POST /recommend : all crops, sorted by predicted yield (descending)
- POST /explain   : local explanation (SHAP values) of one prediction
- GET  /health    : API status
- GET  /options   : countries and crops known by the model
"""

import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "models/model.joblib")

# Column names expected by the model (same as final_dataset.csv)
COL_AREA = "Area"
COL_ITEM = "Item"
COL_RAINFALL = "Average_rainfall_(mm/year)"
COL_PESTICIDES = "Pesticides_(tons)"
COL_TEMPERATURE = "Average_temperature_(°C)"
FEATURES = [COL_AREA, COL_ITEM, COL_RAINFALL, COL_PESTICIDES, COL_TEMPERATURE]

ml = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, when the API starts."""
    pipeline = joblib.load(MODEL_PATH)
    encoder = pipeline.named_steps["preprocessor"].named_transformers_["cat"]
    ml["pipeline"] = pipeline
    ml["areas"] = set(encoder.categories_[0])   # countries seen during training
    ml["items"] = list(encoder.categories_[1])  # crops seen during training
    # Exact SHAP values for tree models (works on the preprocessed features)
    ml["explainer"] = shap.TreeExplainer(pipeline.named_steps["model"])
    yield
    ml.clear()


app = FastAPI(
    title="Crop Yield API",
    description="Crop yield prediction (t/ha) and crop recommendation.",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------- Input / output schemas ----------

class Context(BaseModel):
    area: str = Field(..., description="Country", examples=["France"])
    rainfall_mm: float = Field(..., ge=0, description="Average annual rainfall (mm/year)", examples=[867])
    pesticides_tons: float = Field(..., ge=0, description="Amount of pesticides used in the country (tons)", examples=[75000])
    temperature_c: float = Field(..., ge=-50, le=60, description="Average temperature (°C)", examples=[12.5])


class CropData(Context):
    item: str = Field(..., description="Crop", examples=["Wheat"])


class Prediction(BaseModel):
    item: str
    predicted_yield_tons_per_ha: float


class Contribution(BaseModel):
    feature: str
    value: str | float
    contribution: float


class Explanation(BaseModel):
    item: str
    base_value: float
    predicted_yield_tons_per_ha: float
    contributions: list[Contribution]


class Recommendation(BaseModel):
    area: str
    recommendations: list[Prediction]


# ---------- Helpers ----------

def check_area(area: str) -> None:
    if area not in ml["areas"]:
        raise HTTPException(
            status_code=422,
            detail=f"Country unknown to the model: '{area}'. Available countries: {sorted(ml['areas'])}",
        )


def check_item(item: str) -> None:
    if item not in ml["items"]:
        raise HTTPException(
            status_code=422,
            detail=f"Crop unknown to the model: '{item}'. Available crops: {ml['items']}",
        )


def build_rows(context: Context, items: list[str]) -> pd.DataFrame:
    """One row per crop, all with the same context, in the format expected by the model."""
    return pd.DataFrame({
        COL_AREA: context.area,
        COL_ITEM: items,
        COL_RAINFALL: context.rainfall_mm,
        COL_PESTICIDES: context.pesticides_tons,
        COL_TEMPERATURE: context.temperature_c,
    })


# ---------- Endpoints ----------

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "pipeline" in ml}


@app.get("/options")
def options():
    """Countries and crops known by the model (used by the front-end for the dropdowns)."""
    return {"areas": sorted(ml["areas"]), "items": ml["items"]}


@app.post("/predict", response_model=Prediction)
def predict(data: CropData):
    check_area(data.area)
    check_item(data.item)

    X = build_rows(data, [data.item])
    predicted_yield = float(ml["pipeline"].predict(X)[0])
    return Prediction(item=data.item, predicted_yield_tons_per_ha=round(predicted_yield, 4))


@app.post("/recommend", response_model=Recommendation)
def recommend(context: Context):
    check_area(context.area)

    X = build_rows(context, ml["items"])
    yields = ml["pipeline"].predict(X)

    predictions = [
        Prediction(item=item, predicted_yield_tons_per_ha=round(float(y), 4))
        for item, y in zip(ml["items"], yields)
    ]
    predictions.sort(key=lambda p: p.predicted_yield_tons_per_ha, reverse=True)
    return Recommendation(area=context.area, recommendations=predictions)


@app.post("/explain", response_model=Explanation)
def explain(data: CropData):
    """Local explanation of one prediction with SHAP values.

    The model sees one-hot encoded columns (Area_France, Item_Wheat, ...): their SHAP
    values are summed back to the original variable, so that each of the 5 inputs gets
    one contribution. base_value + sum(contributions) = predicted yield.
    """
    check_area(data.area)
    check_item(data.item)

    X = build_rows(data, [data.item])
    preprocessor = ml["pipeline"].named_steps["preprocessor"]
    shap_values = ml["explainer"].shap_values(preprocessor.transform(X))[0]
    base_value = float(ml["explainer"].expected_value[0])

    # Map each preprocessed column back to its original variable
    totals = dict.fromkeys(FEATURES, 0.0)
    for name, value in zip(preprocessor.get_feature_names_out(), shap_values):
        original = next(f for f in FEATURES if name == f or name.startswith(f + "_"))
        totals[original] += float(value)

    contributions = [
        Contribution(feature=f, value=X.iloc[0][f], contribution=round(totals[f], 4))
        for f in FEATURES
    ]
    return Explanation(
        item=data.item,
        base_value=round(base_value, 4),
        predicted_yield_tons_per_ha=round(base_value + sum(totals.values()), 4),
        contributions=contributions,
    )
