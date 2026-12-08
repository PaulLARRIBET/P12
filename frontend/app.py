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

# Readable labels for the variables returned by /explain
FEATURE_LABELS = {
    "Area": ("Country", "{}"),
    "Item": ("Crop", "{}"),
    "Average_rainfall_(mm/year)": ("Rainfall", "{:,.0f} mm/year"),
    "Pesticides_(tons)": ("Pesticides", "{:,.0f} t"),
    "Average_temperature_(°C)": ("Temperature", "{:.1f} °C"),
}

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


def explanation_chart(explanation):
    """Waterfall chart: from the model's average prediction to this prediction."""
    contribs = sorted(explanation["contributions"], key=lambda c: abs(c["contribution"]), reverse=True)

    rows, running = [], explanation["base_value"]
    rows.append({"Step": "Average prediction", "start": 0.0, "end": running,
                 "Contribution": running, "Effect": "Reference"})
    for c in contribs:
        name, fmt = FEATURE_LABELS.get(c["feature"], (c["feature"], "{}"))
        rows.append({"Step": f"{name} = {fmt.format(c['value'])}", "start": running,
                     "end": running + c["contribution"], "Contribution": c["contribution"],
                     "Effect": "Increases yield" if c["contribution"] >= 0 else "Decreases yield"})
        running += c["contribution"]
    rows.append({"Step": "Prediction", "start": 0.0, "end": explanation["predicted_yield_tons_per_ha"],
                 "Contribution": explanation["predicted_yield_tons_per_ha"], "Effect": "Reference"})

    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar()
        .encode(
            y=alt.Y("Step:N", sort=list(df["Step"]), title=None),
            x=alt.X("start:Q", title="Yield (t/ha)"),
            x2="end:Q",
            color=alt.Color(
                "Effect:N",
                scale=alt.Scale(
                    domain=["Increases yield", "Decreases yield", "Reference"],
                    range=["#2e8b57", "#d1495b", "#8c8c8c"],
                ),
                legend=alt.Legend(orient="bottom", title=None),
            ),
            tooltip=["Step", alt.Tooltip("Contribution:Q", format="+.2f", title="Contribution (t/ha)")],
        )
    )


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

            explanation = call_api("explain", {**context, "item": item})
            if explanation:
                st.subheader("Why this prediction?")
                st.caption(
                    "Local explanation (SHAP values): starting from the model's average prediction, "
                    "each variable pushes the yield **up** (green) or **down** (red) for this specific input."
                )
                st.altair_chart(explanation_chart(explanation), width="stretch")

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
