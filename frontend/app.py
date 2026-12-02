"""Streamlit front-end for the crop yield API.

No Machine Learning logic here: the app only queries the FastAPI API.
Run with: streamlit run frontend/app.py
"""

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
TIMEOUT = 10  # seconds

YIELD_COL = "Predicted yield (t/ha)"

st.set_page_config(page_title="Crop Yield", page_icon="🌾", layout="centered")


# ---------- API calls ----------

@st.cache_data(ttl=300)
def load_options():
    """Countries and crops known by the model, fetched from the API."""
    r = requests.get(f"{API_URL}/options", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def call_api(endpoint, payload):
    """POST to the API. Returns the JSON, or displays the error and returns None."""
    try:
        r = requests.post(f"{API_URL}/{endpoint}", json=payload, timeout=TIMEOUT)
    except requests.RequestException as e:
        st.error(f"Unable to reach the API ({API_URL}): {e}")
        return None
    if r.status_code != 200:
        detail = r.json().get("detail", r.text) if r.headers.get("content-type", "").startswith("application/json") else r.text
        st.error(f"API error ({r.status_code}): {detail}")
        return None
    return r.json()


# ---------- Header ----------

st.title("🌾 Crop Yield Prediction")

try:
    options = load_options()
except requests.RequestException as e:
    st.error(f"Unable to reach the API ({API_URL}). Make sure it is running.\n\n{e}")
    st.stop()

mode = st.radio("Mode", ["Prediction", "Recommendation"], horizontal=True)

if mode == "Prediction":
    st.caption("Predicted yield for **one crop** in a given context.")
else:
    st.caption("All crops, ranked by predicted yield, for a given context.")


# ---------- Context form ----------

with st.form("context"):
    col1, col2 = st.columns(2)
    with col1:
        area = st.selectbox(
            "Country", options["areas"],
            index=options["areas"].index("France") if "France" in options["areas"] else 0,
        )
    with col2:
        item = st.selectbox("Crop", options["items"]) if mode == "Prediction" else None

    temperature = st.slider("Average temperature (°C)", min_value=-50.0, max_value=60.0, value=20.0, step=0.1)
    rainfall = st.slider("Average rainfall (mm/year)", min_value=0, max_value=3500, value=1100, step=10)
    pesticides = st.number_input(
        "Amount of pesticides used in the country (tons)", min_value=0.0, max_value=500_000.0, value=2000.0, step=100.0,
    )

    submitted = st.form_submit_button("Predict" if mode == "Prediction" else "Recommend", type="primary")


# ---------- Results ----------

if submitted:
    context = {
        "area": area,
        "rainfall_mm": rainfall,
        "pesticides_tons": pesticides,
        "temperature_c": temperature,
    }

    if mode == "Prediction":
        with st.spinner("Querying the API…"):
            result = call_api("predict", {**context, "item": item})
        if result:
            st.metric(
                label=f"Predicted yield — {result['item']} ({area})",
                value=f"{result['predicted_yield_tons_per_ha']:.2f} t/ha",
            )

    else:
        with st.spinner("Querying the API…"):
            result = call_api("recommend", context)
        if result:
            df = pd.DataFrame(result["recommendations"]).rename(columns={
                "item": "Crop",
                "predicted_yield_tons_per_ha": YIELD_COL,
            })

            best = df.iloc[0]
            st.success(f"Best crop for **{area}**: **{best['Crop']}** ({best[YIELD_COL]:.2f} t/ha)")

            chart = (
                alt.Chart(df)
                .mark_bar()
                .encode(
                    x=alt.X(f"{YIELD_COL}:Q"),
                    y=alt.Y("Crop:N", sort="-x", title=None),  # descending order
                    tooltip=["Crop", alt.Tooltip(f"{YIELD_COL}:Q", format=".2f")],
                )
            )
            st.altair_chart(chart, width="stretch")

            df.index = range(1, len(df) + 1)  # rank 1, 2, 3…
            st.dataframe(df.style.format({YIELD_COL: "{:.2f}"}), width="stretch")
