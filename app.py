import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import joblib
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

st.set_page_config(
    page_title="KL Weather Analytics",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = Path(__file__).parent
WEATHER_FILE = DATA_DIR / "kl_weather_clean.csv"
PREDICTION_FILE = DATA_DIR / "final_prediction_results.csv"
EXPERIMENT_FILE = DATA_DIR / "experiment_comparison.csv"
FORECAST_FILE = DATA_DIR / "rainfall_forecast.csv"
MODEL_FILE = DATA_DIR / "final_rainfall_model.pkl"

FEATURES = [
    "weather_code", "temperature_2m_mean", "temperature_2m_max",
    "temperature_2m_min", "apparent_temperature_mean", "precipitation_sum",
    "precipitation_hours", "wind_speed_10m_max", "wind_gusts_10m_max",
    "wind_direction_10m_dominant", "shortwave_radiation_sum",
    "sunshine_duration", "et0_fao_evapotranspiration", "month",
    "rain_yesterday", "rain_last_7_days"
]

@st.cache_data
def load_csv(path):
    return pd.read_csv(path)

@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)

def require_file(path):
    if not path.exists():
        st.error(f"Required file not found: {path.name}. Put it in the same folder as app.py.")
        st.stop()

for required in [WEATHER_FILE, PREDICTION_FILE, EXPERIMENT_FILE, FORECAST_FILE]:
    require_file(required)

weather = load_csv(WEATHER_FILE)
predictions = load_csv(PREDICTION_FILE)
experiments = load_csv(EXPERIMENT_FILE)
forecast = load_csv(FORECAST_FILE)

weather["time"] = pd.to_datetime(weather["time"], errors="coerce")
weather = weather.dropna(subset=["time"]).copy()
weather["year"] = weather["time"].dt.year
weather["month_name"] = weather["time"].dt.strftime("%b")
weather["month_period"] = weather["time"].dt.to_period("M").dt.to_timestamp()

forecast["Month"] = pd.to_datetime(forecast["Month"], errors="coerce")
forecast = forecast.dropna(subset=["Month"]).sort_values("Month")

# Sidebar navigation
st.sidebar.title("🌦️ KL Weather")
st.sidebar.caption("Historical analysis • Rainfall prediction • Projection")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Prediction", "Projection"],
    index=0
)
st.sidebar.divider()
st.sidebar.caption("Data source: Open-Meteo Historical Weather API")
st.sidebar.caption("Historical period in supplied data: Jan 2016 – Nov 2026")

st.title("Kuala Lumpur Weather Analytics")
st.caption("An interactive dashboard for historical weather patterns, next-day heavy-rain prediction and six-month rainfall projection.")

if page == "Overview":
    st.header("1. Historical Weather Overview")
    years = sorted(weather["year"].dropna().unique().astype(int).tolist())
    selected_years = st.sidebar.multiselect(
        "Filter by year",
        years,
        default=years
    )
    if not selected_years:
        st.warning("Select at least one year to display the overview.")
        st.stop()

    view = weather[weather["year"].isin(selected_years)].copy()
    total_rain = view["precipitation_sum"].sum()
    avg_temp = view["temperature_2m_mean"].mean()
    avg_daily_rain = view["precipitation_sum"].mean()
    heavy_days = int((view["precipitation_sum"] >= 10).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total rainfall", f"{total_rain:,.1f} mm")
    c2.metric("Average temperature", f"{avg_temp:.1f} °C")
    c3.metric("Average daily rainfall", f"{avg_daily_rain:.1f} mm")
    c4.metric("Heavy-rain days", f"{heavy_days:,}")

    monthly = (
        view.groupby("month_period", as_index=False)
        .agg(
            monthly_rainfall=("precipitation_sum", "sum"),
            mean_temperature=("temperature_2m_mean", "mean")
        )
    )
    left, right = st.columns(2)
    with left:
        fig = px.line(
            monthly, x="month_period", y="monthly_rainfall",
            markers=True, title="Monthly Rainfall Trend",
            labels={"month_period": "Month", "monthly_rainfall": "Rainfall (mm)"}
        )
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.line(
            monthly, x="month_period", y="mean_temperature",
            markers=True, title="Monthly Average Temperature",
            labels={"month_period": "Month", "mean_temperature": "Temperature (°C)"}
        )
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Rainfall distribution")
    rain_hist = px.histogram(
        view, x="precipitation_sum", nbins=35,
        title="Distribution of Daily Rainfall",
        labels={"precipitation_sum": "Daily rainfall (mm)"}
    )
    st.plotly_chart(rain_hist, use_container_width=True)

    st.subheader("Filtered weather records")
    st.dataframe(
        view[["time", "temperature_2m_mean", "temperature_2m_max",
              "precipitation_sum", "precipitation_hours", "wind_speed_10m_max"]]
        .sort_values("time", ascending=False),
        use_container_width=True,
        hide_index=True
    )

elif page == "Prediction":
    st.header("2. Next-Day Heavy Rainfall Prediction")
    st.write(
        "The classification target is whether the following day's precipitation "
        "is at least 10 mm. Choose a historical day's weather conditions to see "
        "the model's prediction for the following day."
    )

    # Test-set evaluation based on supplied actual/predicted labels
    y_true = predictions["Actual"].astype(int)
    y_pred = predictions["Predicted"].astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Precision", f"{prec:.1%}")
    m3.metric("Recall", f"{rec:.1%}")
    m4.metric("F1-score", f"{f1:.3f}")

    st.info(
        "These metrics are calculated from the supplied 796-row test prediction file. "
        "ROC-AUC is not displayed because the file contains class labels, not prediction probabilities."
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_fig = px.imshow(
        cm, text_auto=True, aspect="auto",
        x=["Predicted: No heavy rain", "Predicted: Heavy rain"],
        y=["Actual: No heavy rain", "Actual: Heavy rain"],
        color_continuous_scale="Blues",
        title="Confusion Matrix – Held-out Test Set"
    )
    st.plotly_chart(cm_fig, use_container_width=True)

    st.subheader("Model experiment comparison")
    exp_sorted = experiments.sort_values("F1 Score", ascending=False)
    best_row = exp_sorted.iloc[0]
    st.write(
        f"Highest cross-validation F1-score in the supplied experiment table: "
        f"**{best_row['Technique']} ({best_row['F1 Score']:.3f})**."
    )
    exp_fig = px.bar(
        experiments, x="Technique", y="F1 Score",
        error_y="F1 Std",
        title="F1-score Across 14 Experiments",
        labels={"Technique": "Experiment technique", "F1 Score": "F1-score"}
    )
    exp_fig.update_layout(xaxis_tickangle=-35)
    st.plotly_chart(exp_fig, use_container_width=True)
    st.dataframe(
        experiments[["Experiment", "Technique", "Accuracy", "Precision",
                     "Recall", "F1 Score", "F1 Std"]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Try the trained model")
    st.caption(
        "This interactive example uses the saved Decision Tree pipeline. "
        "It predicts the next-day heavy-rain class from the selected historical day's features."
    )
    try:
        model = load_model()
        available = weather.dropna(subset=FEATURES).copy()
        available["date_label"] = available["time"].dt.strftime("%Y-%m-%d")
        chosen_date = st.selectbox(
            "Choose a historical date",
            available["date_label"].tolist()[::-1][:500],
            index=0
        )
        row = available.loc[available["date_label"] == chosen_date].iloc[0]
        input_df = pd.DataFrame([{feature: row[feature] for feature in FEATURES}])
        if st.button("Predict next-day heavy rain", type="primary"):
            prediction = int(model.predict(input_df)[0])
            if prediction == 1:
                st.error("Model prediction: Heavy rain (at least 10 mm) tomorrow.")
            else:
                st.success("Model prediction: Not heavy rain tomorrow.")
            st.caption("This is a model classification, not an official weather warning.")
    except Exception as exc:
        st.warning(
            "The saved model could not be loaded in this environment. "
            "The historical test results and model comparison remain available."
        )
        st.caption(f"Technical detail: {exc}")

    st.subheader("Important features")
    st.write(
        "The supplied feature-importance analysis identifies precipitation amount "
        "as the strongest feature, followed by recent rainfall and wind direction. "
        "Refer to the team's feature-importance chart in the project report."
    )

elif page == "Projection":
    st.header("3. Six-Month Rainfall Projection")
    st.write(
        "The projection view displays the supplied monthly rainfall forecast "
        "and compares the baseline with wetter and drier what-if scenarios."
    )

    scenario = st.selectbox(
        "Select projection scenario",
        ["Baseline forecast", "Wetter scenario (+20%)", "Drier scenario (-20%)"]
    )
    if scenario == "Baseline forecast":
        value_col = "Forecast"
        scenario_label = "Baseline"
    elif scenario == "Wetter scenario (+20%)":
        value_col = "Wetter_20"
        scenario_label = "Wetter (+20%)"
    else:
        value_col = "Drier_20"
        scenario_label = "Drier (-20%)"

    display = forecast.copy()
    display["Selected scenario"] = display[value_col]
    total_projection = display["Selected scenario"].sum()
    avg_projection = display["Selected scenario"].mean()
    highest = display.loc[display["Selected scenario"].idxmax()]

    p1, p2, p3 = st.columns(3)
    p1.metric("Scenario", scenario_label)
    p2.metric("Total across 6 months", f"{total_projection:,.1f} mm")
    p3.metric("Monthly average", f"{avg_projection:,.1f} mm")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=display["Month"], y=display["Selected scenario"],
        mode="lines+markers", name=scenario_label,
        line=dict(width=3)
    ))
    if scenario == "Baseline forecast":
        fig.add_trace(go.Scatter(
            x=display["Month"], y=display["Upper_Bound"],
            mode="lines", line=dict(width=0), showlegend=False,
            hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=display["Month"], y=display["Lower_Bound"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(80,140,200,0.18)", name="Forecast range"
        ))
    fig.update_layout(
        title=f"Monthly Rainfall Projection – {scenario_label}",
        xaxis_title="Month", yaxis_title="Rainfall (mm)",
        hovermode="x unified"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Forecast values")
    show_cols = ["Month", "Forecast", "Lower_Bound", "Upper_Bound", "Wetter_20", "Drier_20"]
    st.dataframe(
        display[show_cols].rename(columns={
            "Month": "Month", "Forecast": "Baseline (mm)",
            "Lower_Bound": "Lower bound (mm)", "Upper_Bound": "Upper bound (mm)",
            "Wetter_20": "Wetter +20% (mm)", "Drier_20": "Drier -20% (mm)"
        }).assign(Month=lambda x: x["Month"].dt.strftime("%b %Y")),
        use_container_width=True,
        hide_index=True
    )
    st.caption(
        "The wetter and drier scenarios use the values supplied in the forecast CSV. "
        "They are scenario comparisons, not guaranteed outcomes."
    )

st.divider()
st.caption(
    "CSC4600 Data Mining Mini Project • Kuala Lumpur Weather • "
    "Historical data: Open-Meteo Historical Weather API"
)
