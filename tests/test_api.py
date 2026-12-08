"""Tests of the FastAPI crop yield API (main.py).

The tests load the real trained model (models/model.joblib).
Run with: pytest
"""

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from main import app  # noqa: E402

CONTEXT = {
    "area": "France",
    "rainfall_mm": 867,
    "pesticides_tons": 75000,
    "temperature_c": 12.5,
}
CROP = {**CONTEXT, "item": "Wheat"}


@pytest.fixture(scope="module")
def client():
    # The "with" block runs the lifespan, which loads the model
    with TestClient(app) as c:
        yield c


# ---------- /health and /options ----------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_options(client):
    r = client.get("/options")
    assert r.status_code == 200
    body = r.json()
    assert "France" in body["areas"]
    assert "Wheat" in body["items"]
    assert body["areas"] == sorted(body["areas"])


# ---------- /predict ----------

def test_predict(client):
    r = client.post("/predict", json=CROP)
    assert r.status_code == 200
    body = r.json()
    assert body["item"] == "Wheat"
    assert body["predicted_yield_tons_per_ha"] > 0


def test_predict_is_deterministic(client):
    first = client.post("/predict", json=CROP).json()
    second = client.post("/predict", json=CROP).json()
    assert first == second


@pytest.mark.parametrize("field, value", [("area", "Atlantis"), ("item", "Banana bread")])
def test_predict_unknown_category(client, field, value):
    r = client.post("/predict", json={**CROP, field: value})
    assert r.status_code == 422
    assert value in r.json()["detail"]


@pytest.mark.parametrize("field, value", [
    ("rainfall_mm", -1),
    ("pesticides_tons", -1),
    ("temperature_c", 61),
    ("temperature_c", -51),
    ("temperature_c", "hot"),
])
def test_predict_invalid_value(client, field, value):
    r = client.post("/predict", json={**CROP, field: value})
    assert r.status_code == 422


def test_predict_missing_field(client):
    payload = {k: v for k, v in CROP.items() if k != "item"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422


# ---------- /recommend ----------

def test_recommend(client):
    r = client.post("/recommend", json=CONTEXT)
    assert r.status_code == 200
    body = r.json()
    items = client.get("/options").json()["items"]

    assert body["area"] == "France"
    assert sorted(p["item"] for p in body["recommendations"]) == sorted(items)

    yields = [p["predicted_yield_tons_per_ha"] for p in body["recommendations"]]
    assert yields == sorted(yields, reverse=True)


def test_recommend_matches_predict(client):
    """The yield of a crop in /recommend is the one returned by /predict."""
    recommendations = client.post("/recommend", json=CONTEXT).json()["recommendations"]
    wheat = next(p for p in recommendations if p["item"] == "Wheat")
    predicted = client.post("/predict", json=CROP).json()
    assert wheat["predicted_yield_tons_per_ha"] == predicted["predicted_yield_tons_per_ha"]


def test_recommend_unknown_area(client):
    r = client.post("/recommend", json={**CONTEXT, "area": "Atlantis"})
    assert r.status_code == 422


# ---------- /explain ----------

def test_explain(client):
    r = client.post("/explain", json=CROP)
    assert r.status_code == 200
    body = r.json()

    assert body["item"] == "Wheat"
    features = [c["feature"] for c in body["contributions"]]
    assert features == [
        "Area",
        "Item",
        "Average_rainfall_(mm/year)",
        "Pesticides_(tons)",
        "Average_temperature_(°C)",
    ]
    values = {c["feature"]: c["value"] for c in body["contributions"]}
    assert values["Area"] == "France"
    assert values["Item"] == "Wheat"
    assert values["Pesticides_(tons)"] == 75000


def test_explain_additivity(client):
    """SHAP property: base value + sum of the contributions = prediction."""
    body = client.post("/explain", json=CROP).json()
    total = body["base_value"] + sum(c["contribution"] for c in body["contributions"])
    assert total == pytest.approx(body["predicted_yield_tons_per_ha"], abs=1e-3)


def test_explain_matches_predict(client):
    explained = client.post("/explain", json=CROP).json()
    predicted = client.post("/predict", json=CROP).json()
    assert explained["predicted_yield_tons_per_ha"] == pytest.approx(
        predicted["predicted_yield_tons_per_ha"], abs=1e-3
    )


@pytest.mark.parametrize("field, value", [("area", "Atlantis"), ("item", "Banana bread")])
def test_explain_unknown_category(client, field, value):
    r = client.post("/explain", json={**CROP, field: value})
    assert r.status_code == 422
