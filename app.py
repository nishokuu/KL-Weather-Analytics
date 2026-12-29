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

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="KL Weather Analytics",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# CUSTOM DESIGN — CLEAN LIGHT THEME + BLUE/PURPLE ACCENTS
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: linear-gradient(180deg, #f7f9ff 0%, #ffffff 38%, #f8faff 100%);
    color: #17233d;
}
[data-testid="stHeader"] {
    background: rgba(247,249,255,0.88);
}
.block-container {
    padding-top: 2.1rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #eef4ff 0%, #f7f5ff 100%);
    border-right: 1px solid #e1e8f7;
}
[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #182b52;
}
h1, h2, h3 {
    color: #172746;
    letter-spacing: -0.035em;
}
h1 {
    font-weight: 800 !important;
    font-size: clamp(2rem, 4vw, 3.15rem) !important;
}
h2 {
    font-weight: 750 !important;
}
p, label, .stCaption {
    color: #65738d;
}
.hero {
    padding: 1.65rem 1.9rem;
    border-radius: 24px;
    background: linear-gradient(115deg, #eaf2ff 0%, #f1edff 55%, #f8faff 100%);
    border: 1px solid #e1e8fb;
    margin-bottom: 1.6rem;
}
.hero-kicker {
    color: #5269a5;
    font-size: .78rem;
    font-weight: 800;
    letter-spacing: .13em;
    text-transform: uppercase;
    margin-bottom: .55rem;
}
.hero-title {
    color: #172746;
    font-size: clamp(1.8rem, 3.4vw, 2.8rem);
    line-height: 1.12;
    font-weight: 800;
    letter-spacing: -.045em;
    margin: 0;
}
.hero-subtitle {
    color: #64728e;
    font-size: 1rem;
    margin-top: .75rem;
    max-width: 850px;
}
.section-intro {
    color: #6c7890;
    margin-top: -.55rem;
    margin-bottom: 1.3rem;
}
.metric-card {
    position: relative;
    overflow: hidden;
    min-height: 142px;
    padding: 1.15rem 1.25rem;
    border-radius: 20px;
    border: 1px solid rgba(220,229,248,.95);
    background: linear-gradient(145deg, #ffffff 0%, #f5f8ff 100%);
    box-shadow: 0 8px 24px rgba(43, 72, 130, .055);
}
.metric-card:after {
    content: "";
    position: absolute;
    width: 105px;
    height: 105px;
    right: -30px;
    top: -38px;
    border-radius: 50%;
    background: linear-gradient(135deg, rgba(109,143,255,.18), rgba(168,123,255,.18));
}
.metric-label {
    color: #697791;
    font-size: .86rem;
    font-weight: 600;
    position: relative;
    z-index: 1;
}
.metric-value {
    color: #1d3158;
    font-size: clamp(1.55rem, 2.5vw, 2.05rem);
    font-weight: 800;
    letter-spacing: -.04em;
    margin-top: .55rem;
    position: relative;
    z-index: 1;
}
.metric-note {
    color: #8793a9;
    font-size: .76rem;
    margin-top: .25rem;
    position: relative;
    z-index: 1;
}
.panel {
    background: #ffffff;
    border: 1px solid #e7ecf6;
    border-radius: 20px;
    padding: 1.1rem 1.2rem .65rem;
    box-shadow: 0 8px 24px rgba(43, 72, 130, .045);
}
div[data-testid="stPlotlyChart"] {
    background: #ffffff;
    border: 1px solid #e7ecf6;
    border-radius: 20px;
    padding: .5rem;
    box-shadow: 0 8px 24px rgba(43, 72, 130, .04);
}
.stButton > button,
.stButton > button p,
.stButton > button span,
[data-testid="stBaseButton-primary"],
[data-testid="stBaseButton-primary"] p,
[data-testid="stBaseButton-primary"] span {
    border: 0;
    border-radius: 12px;
    padding: .62rem 1.15rem;
    font-weight: 700 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    opacity: 1 !important;
    background: linear-gradient(110deg, #477fe8, #8065df);
    box-shadow: 0 7px 18px rgba(94, 111, 220, .22);
}
.stButton > button:hover,
.stButton > button:hover p,
.stButton > button:hover span {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    border: 0;
    background: linear-gradient(110deg, #356edb, #7054d1);
}
.stSelectbox > div > div, .stMultiSelect > div > div {
    border-radius: 12px;
    border-color: #dfe6f3;
    background: #ffffff;
}
div[data-testid="stAlert"] {
    border-radius: 14px;
}
div[data-testid="stDataFrame"] {
    border: 1px solid #e7ecf6;
    border-radius: 14px;
    overflow: hidden;
}
hr {
    border-color: #e6ebf5;
}
.footer {
    color: #8a96aa;
    text-align: center;
    font-size: .8rem;
    padding-top: .6rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# FILES AND MODEL
# ---------------------------------------------------------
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
        st.error(
            f"Required file not found: **{path.name}**. "
            "Please keep it in the same folder as `app.py`."
        )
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

# Shared Plotly styling
PLOT_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(255,255,255,0)",
    plot_bgcolor="rgba(255,255,255,0)",
    font=dict(family="DM Sans, sans-serif", color="#65738d", size=12),
    title=dict(font=dict(size=16, color="#243657"), x=0.02, xanchor="left"),
    margin=dict(l=25, r=20, t=65, b=35),
    hoverlabel=dict(bgcolor="#172746", font_color="#ffffff"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
)

def style_fig(fig, height=390):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    fig.update_xaxes(showgrid=False, linecolor="#e7ecf6", zeroline=False)
    fig.update_yaxes(gridcolor="#edf1f8", zeroline=False)
    return fig

def metric_card(label, value, note="", accent="blue"):
    accents = {
        "blue": "linear-gradient(120deg, #eaf2ff, #f7f9ff)",
        "purple": "linear-gradient(120deg, #f0ebff, #fbf9ff)",
        "cyan": "linear-gradient(120deg, #e8f8ff, #f8fcff)",
        "pink": "linear-gradient(120deg, #fff0f7, #fffaff)"
    }
    st.markdown(
        f"""
        <div class="metric-card" style="background:{accents.get(accent, accents['blue'])}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

def page_heading(kicker, title, description):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{description}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌦️ KL Weather")
    st.caption("WEATHER ANALYTICS")
    st.markdown("---")
    page = st.radio(
        "DASHBOARD MENU",
        ["Overview", "Prediction", "Projection"],
        index=0,
        label_visibility="visible"
    )
    st.markdown("---")
    st.markdown("**📍 Location**")
    st.write("Kuala Lumpur, Malaysia")
    st.markdown("**📅 Historical period**")
    st.write("January 2016 – November 2026")
    st.markdown("---")
    st.caption("Data source")
    st.caption("Open-Meteo Historical Weather API")
    st.caption("CCS4600 · Data Mining Mini Project")

# ---------------------------------------------------------
# OVERVIEW
# ---------------------------------------------------------
if page == "Overview":
    page_heading(
        "WEATHER INSIGHTS  /  01",
        "Kuala Lumpur Weather Analytics",
        "Explore historical rainfall and temperature patterns in Kuala Lumpur. "
        "Use the year filter to investigate changes over time."
    )

    years = sorted(weather["year"].dropna().unique().astype(int).tolist())
    selected_years = st.sidebar.multiselect(
        "FILTER BY YEAR",
        years,
        default=years
    )

    if not selected_years:
        st.warning("Select at least one year in the sidebar to display the overview.")
        st.stop()

    view = weather[weather["year"].isin(selected_years)].copy()
    total_rain = view["precipitation_sum"].sum()
    avg_temp = view["temperature_2m_mean"].mean()
    avg_daily_rain = view["precipitation_sum"].mean()
    heavy_days = int((view["precipitation_sum"] >= 10).sum())

    st.markdown("### At a glance")
    st.markdown(
        f'<p class="section-intro">Summary for {len(selected_years)} selected year(s) '
        f'and {len(view):,} daily weather records.</p>',
        unsafe_allow_html=True
    )
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        metric_card("Total rainfall", f"{total_rain:,.1f} mm", "Accumulated precipitation", "blue")
    with k2:
        metric_card("Average temperature", f"{avg_temp:.1f} °C", "Mean daily temperature", "purple")
    with k3:
        metric_card("Average daily rainfall", f"{avg_daily_rain:.1f} mm", "Across selected records", "cyan")
    with k4:
        metric_card("Heavy-rain days", f"{heavy_days:,}", "Days with rainfall ≥ 10 mm", "pink")

    monthly = (
        view.groupby("month_period", as_index=False)
        .agg(
            monthly_rainfall=("precipitation_sum", "sum"),
            mean_temperature=("temperature_2m_mean", "mean")
        )
    )

    st.markdown("### Historical trends")
    left, right = st.columns(2)
    with left:
        fig = px.line(
            monthly, x="month_period", y="monthly_rainfall",
            markers=True, title="Monthly rainfall trend",
            labels={"month_period": "Month", "monthly_rainfall": "Rainfall (mm)"}
        )
        fig.update_traces(line=dict(color="#477fe8", width=3), marker=dict(size=6, color="#8065df"))
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with right:
        fig = px.line(
            monthly, x="month_period", y="mean_temperature",
            markers=True, title="Monthly average temperature",
            labels={"month_period": "Month", "mean_temperature": "Temperature (°C)"}
        )
        fig.update_traces(line=dict(color="#8065df", width=3), marker=dict(size=6, color="#4eb6d9"))
        fig.update_layout(hovermode="x unified")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    st.markdown("### Daily rainfall distribution")
    rain_hist = px.histogram(
        view, x="precipitation_sum", nbins=35,
        title="Distribution of daily rainfall",
        labels={"precipitation_sum": "Daily rainfall (mm)", "count": "Number of days"},
        color_discrete_sequence=["#6d83e8"]
    )
    st.plotly_chart(style_fig(rain_hist, 360), use_container_width=True)

    with st.expander("View filtered weather records"):
        st.dataframe(
            view[["time", "temperature_2m_mean", "temperature_2m_max",
                  "precipitation_sum", "precipitation_hours", "wind_speed_10m_max"]]
            .sort_values("time", ascending=False),
            use_container_width=True,
            hide_index=True
        )

# ---------------------------------------------------------
# PREDICTION
# ---------------------------------------------------------
elif page == "Prediction":
    page_heading(
        "MACHINE LEARNING  /  02",
        "Next-Day Heavy Rainfall Prediction",
        "Evaluate the classification model and test its prediction using a selected "
        "historical day's weather conditions."
    )

    st.markdown("### Model performance")
    st.markdown(
        '<p class="section-intro">Evaluation metrics are calculated from the supplied held-out test predictions.</p>',
        unsafe_allow_html=True
    )

    y_true = predictions["Actual"].astype(int)
    y_pred = predictions["Predicted"].astype(int)
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_card("Accuracy", f"{acc:.1%}", "Overall correct predictions", "blue")
    with m2:
        metric_card("Precision", f"{prec:.1%}", "Correct heavy-rain alerts", "purple")
    with m3:
        metric_card("Recall", f"{rec:.1%}", "Heavy-rain cases identified", "cyan")
    with m4:
        metric_card("F1-score", f"{f1:.3f}", "Precision and recall balance", "pink")

    st.info(
        "Metrics are calculated from the supplied 796-row test prediction file. "
        "ROC-AUC is not displayed because the file contains class labels, not prediction probabilities."
    )

    st.markdown("### Prediction evaluation")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm_fig = px.imshow(
        cm, text_auto=True, aspect="auto",
        x=["No heavy rain", "Heavy rain"],
        y=["No heavy rain", "Heavy rain"],
        color_continuous_scale=[[0, "#edf3ff"], [0.5, "#91b7f2"], [1, "#345fc2"]],
        title="Confusion matrix – held-out test set",
        labels={"x": "Predicted class", "y": "Actual class", "color": "Records"}
    )
    st.plotly_chart(style_fig(cm_fig, 430), use_container_width=True)

    st.markdown("### Model experiment comparison")
    exp_sorted = experiments.sort_values("F1 Score", ascending=False)
    best_row = exp_sorted.iloc[0]
    st.markdown(
        f"""
        <div class="panel">
            <div style="color:#75819a;font-size:.85rem;font-weight:600">BEST CROSS-VALIDATION RESULT</div>
            <div style="font-size:1.55rem;font-weight:800;color:#253c70;margin-top:.25rem">
                {best_row['Technique']}
            </div>
            <div style="color:#6d7a92;margin-top:.15rem">F1-score: {best_row['F1 Score']:.3f}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    exp_fig = px.bar(
        experiments, x="Technique", y="F1 Score",
        error_y="F1 Std",
        title="F1-score across 14 experiments",
        labels={"Technique": "Experiment technique", "F1 Score": "F1-score"},
        color="F1 Score",
        color_continuous_scale=["#c9d8ff", "#477fe8", "#8065df"]
    )
    exp_fig.update_layout(coloraxis_showscale=False, xaxis_tickangle=-35)
    st.plotly_chart(style_fig(exp_fig, 470), use_container_width=True)

    with st.expander("View full experiment comparison table"):
        st.dataframe(
            experiments[["Experiment", "Technique", "Accuracy", "Precision",
                         "Recall", "F1 Score", "F1 Std"]],
            use_container_width=True,
            hide_index=True
        )

    st.markdown("### Try the trained model")
    st.markdown(
        '<p class="section-intro">Select a historical date to predict whether the following day '
        'will receive at least 10 mm of rainfall.</p>',
        unsafe_allow_html=True
    )

    try:
        model = load_model()
        available = weather.dropna(subset=FEATURES).copy()
        available["date_label"] = available["time"].dt.strftime("%Y-%m-%d")
        date_options = available["date_label"].drop_duplicates().tolist()[::-1][:500]

        chosen_date = st.selectbox("Choose a historical date", date_options)
        row = available.loc[available["date_label"] == chosen_date].iloc[0]
        input_df = pd.DataFrame([{feature: row[feature] for feature in FEATURES}])

        if st.button("🌧️ Predict next-day heavy rain", type="primary"):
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

    st.markdown("### Important features")
    st.write(
        "The supplied feature-importance analysis identifies precipitation amount "
        "as the strongest feature, followed by recent rainfall and wind direction. "
        "Refer to the team's feature-importance chart in the project report."
    )

# ---------------------------------------------------------
# PROJECTION
# ---------------------------------------------------------
elif page == "Projection":
    page_heading(
        "RAINFALL OUTLOOK  /  03",
        "Six-Month Rainfall Projection",
        "Explore the supplied monthly rainfall forecast and compare baseline, "
        "wetter and drier what-if scenarios."
    )

    scenario = st.selectbox(
        "SELECT PROJECTION SCENARIO",
        ["Baseline forecast", "Wetter scenario (+20%)", "Drier scenario (-20%)"]
    )

    if scenario == "Baseline forecast":
        value_col = "Forecast"
        scenario_label = "Baseline"
        accent = "#477fe8"
    elif scenario == "Wetter scenario (+20%)":
        value_col = "Wetter_20"
        scenario_label = "Wetter (+20%)"
        accent = "#8065df"
    else:
        value_col = "Drier_20"
        scenario_label = "Drier (-20%)"
        accent = "#36a6c8"

    display = forecast.copy()
    display["Selected scenario"] = display[value_col]
    total_projection = display["Selected scenario"].sum()
    avg_projection = display["Selected scenario"].mean()
    highest = display.loc[display["Selected scenario"].idxmax()]

    st.markdown("### Scenario summary")
    p1, p2, p3 = st.columns(3)
    with p1:
        metric_card("Selected scenario", scenario_label, "Current what-if view", "purple")
    with p2:
        metric_card("Total across 6 months", f"{total_projection:,.1f} mm", "Cumulative projected rainfall", "blue")
    with p3:
        metric_card("Monthly average", f"{avg_projection:.1f} mm", "Average projected rainfall", "cyan")

    fig = go.Figure()
    if scenario == "Baseline forecast":
        fig.add_trace(go.Scatter(
            x=display["Month"], y=display["Upper_Bound"],
            mode="lines", line=dict(width=0), showlegend=False,
            hoverinfo="skip"
        ))
        fig.add_trace(go.Scatter(
            x=display["Month"], y=display["Lower_Bound"],
            mode="lines", line=dict(width=0), fill="tonexty",
            fillcolor="rgba(71,127,232,0.14)", name="Forecast range"
        ))

    fig.add_trace(go.Scatter(
        x=display["Month"], y=display["Selected scenario"],
        mode="lines+markers", name=scenario_label,
        line=dict(width=4, color=accent),
        marker=dict(size=10, color=accent, line=dict(width=2, color="#ffffff"))
    ))
    fig.update_layout(
        title=f"Monthly rainfall projection – {scenario_label}",
        xaxis_title="Month",
        yaxis_title="Rainfall (mm)",
        hovermode="x unified"
    )
    st.markdown("### Monthly forecast trend")
    st.plotly_chart(style_fig(fig, 440), use_container_width=True)

    st.markdown("### Forecast values")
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

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.markdown("---")
st.markdown(
    '<div class="footer">CCS4600 Data Mining Mini Project · Kuala Lumpur Weather Analytics '
    '· Historical data: Open-Meteo Historical Weather API</div>',
    unsafe_allow_html=True
)
