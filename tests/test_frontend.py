"""Tests of the Streamlit front-end (frontend/app.py).

The API is replaced by a fake one (requests.get / requests.post are mocked),
so these tests only need the front-end dependencies.
Run with: pytest
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

import requests  # noqa: E402

APP = str(Path(__file__).resolve().parent.parent / "frontend" / "app.py")

OPTIONS = {"areas": ["France", "Kenya"], "items": ["Potatoes", "Wheat"]}
PREDICTION = {"item": "Wheat", "predicted_yield_tons_per_ha": 6.6169}
EXPLANATION = {
    "item": "Wheat",
    "base_value": 7.139,
    "predicted_yield_tons_per_ha": 6.6169,
    "contributions": [
        {"feature": "Area", "value": "France", "contribution": 0.2568},
        {"feature": "Item", "value": "Wheat", "contribution": -5.3454},
        {"feature": "Average_rainfall_(mm/year)", "value": 867.0, "contribution": 0.9981},
        {"feature": "Pesticides_(tons)", "value": 75000.0, "contribution": 1.7029},
        {"feature": "Average_temperature_(°C)", "value": 12.5, "contribution": 1.8655},
    ],
}
RECOMMENDATION = {
    "area": "France",
    "recommendations": [
        {"item": "Potatoes", "predicted_yield_tons_per_ha": 32.42},
        {"item": "Wheat", "predicted_yield_tons_per_ha": 6.62},
    ],
}


def response(body, status=200):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body
    r.headers = {"content-type": "application/json"}
    r.raise_for_status.return_value = None
    return r


def fake_post(url, json, timeout):
    endpoint = url.rsplit("/", 1)[-1]
    return response({"predict": PREDICTION, "explain": EXPLANATION, "recommend": RECOMMENDATION}[endpoint])


@pytest.fixture(autouse=True)
def clear_cache():
    # load_options() is cached by Streamlit: start every test from scratch
    st.cache_data.clear()


@pytest.fixture
def api():
    """Fake API: GET /options and POST /predict, /explain, /recommend."""
    with patch("requests.get", return_value=response(OPTIONS)) as get, \
         patch("requests.post", side_effect=fake_post) as post:
        yield get, post


def run_app():
    return AppTest.from_file(APP, default_timeout=30).run()


def posted_endpoints(post):
    return [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list]


# ---------- Page layout ----------

def test_form_widgets(api):
    at = run_app()
    assert not at.exception
    assert at.radio[0].options == ["Prediction", "Recommendation"]
    assert at.selectbox[0].options == OPTIONS["areas"]   # countries come from the API
    assert at.selectbox[0].value == "France"
    assert at.selectbox[1].options == OPTIONS["items"]   # crops come from the API
    assert [s.label for s in at.slider] == ["Average temperature (°C)", "Average rainfall (mm/year)"]
    assert len(at.number_input) == 1                      # pesticides
    assert at.button[0].label == "Predict"


def test_recommendation_mode_hides_crop(api):
    at = run_app()
    at.radio[0].set_value("Recommendation").run()
    assert len(at.selectbox) == 1  # only the country
    assert at.button[0].label == "Recommend"


# ---------- Prediction mode ----------

def test_prediction(api):
    _, post = api
    at = run_app()
    at.selectbox[1].set_value("Wheat")
    at.button[0].click().run()

    assert not at.exception
    assert posted_endpoints(post) == ["predict", "explain"]
    payload = post.call_args_list[0].kwargs["json"]
    assert payload["area"] == "France" and payload["item"] == "Wheat"
    assert set(payload) == {"area", "item", "rainfall_mm", "pesticides_tons", "temperature_c"}

    assert at.metric[0].value == "6.62 t/ha"
    assert at.subheader[0].value == "Why this prediction?"
    assert len(at.get("vega_lite_chart")) == 1  # explanation chart


# ---------- Recommendation mode ----------

def test_recommendation(api):
    _, post = api
    at = run_app()
    at.radio[0].set_value("Recommendation").run()
    at.button[0].click().run()

    assert not at.exception
    assert posted_endpoints(post) == ["recommend"]
    assert "item" not in post.call_args.kwargs["json"]

    assert "Potatoes" in at.success[0].value                # best crop
    assert len(at.get("vega_lite_chart")) == 1              # bar chart
    table = at.dataframe[0].value
    assert list(table["Crop"]) == ["Potatoes", "Wheat"]     # sorted by yield


# ---------- Errors ----------

def test_api_error_is_displayed(api):
    _, post = api
    post.side_effect = lambda url, json, timeout: response({"detail": "Crop unknown to the model"}, status=422)
    at = run_app()
    at.button[0].click().run()

    assert not at.exception
    assert "Crop unknown to the model" in at.error[0].value
    assert len(at.metric) == 0


def test_api_unreachable():
    with patch("requests.get", side_effect=requests.ConnectionError("connection refused")):
        at = run_app()
    assert not at.exception
    assert "Unable to reach the API" in at.error[0].value
    assert len(at.button) == 0  # the app stops before the form
