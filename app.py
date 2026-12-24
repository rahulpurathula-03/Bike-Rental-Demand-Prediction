

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Bike Rental Demand | Analytics",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# CUSTOM DESIGN
# ==========================================
st.markdown("""
<style>

/* ===== PROFESSIONAL DASHBOARD BACKGROUND ===== */

.stApp {
    background: linear-gradient(
        135deg,
        #F4F7FB 0%,
        #EAF1F7 50%,
        #F7FAFC 100%
    ) !important;

    background-attachment: fixed;
    color: #18334D;
}

.block-container {
    max-width: 1400px;
    padding-top: 1.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3, p, label {
    color: #18334d;
}

.hero {
    background: linear-gradient(120deg, #102e4a, #176b70);
    padding: 30px;
    border-radius: 18px;
    margin-bottom: 25px;
    box-shadow: 0 5px 20px rgba(15, 45, 70, 0.15);
}

.hero h1 {
    color: white !important;
    font-size: 32px;
    margin-bottom: 8px;
}

.hero p {
    color: #e1f1f2 !important;
    font-size: 16px;
    margin-bottom: 0;
}


/* ===== PROFESSIONAL KPI CARDS ===== */

[data-testid="stMetric"] {
    background: #FFFFFF !important;
    padding: 22px 20px !important;
    border-radius: 16px !important;
    border: 1px solid #E1EAF2 !important;
    box-shadow: 0 5px 18px rgba(24, 51, 77, 0.07) !important;
    transition: all 0.2s ease-in-out;
}

[data-testid="stMetricLabel"] {
    color: #526B80 !important;
    font-size: 14px !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #123C69 !important;
    font-size: 29px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricLabel"] {
    color: #526b80 !important;
}

[data-testid="stMetricValue"] {
    color: #123c69 !important;
}

[data-testid="stSidebar"] {
    background: #e5edf4;
}

[data-testid="stSidebar"] * {
    color: #18334d !important;
}

[data-testid="stDataFrame"] {
    background: white;
    border-radius: 12px;
}

div[data-testid="stPlotlyChart"],
div[data-testid="stArrowVegaLiteChart"],
div[data-testid="stVegaLiteChart"] {
    background: white;
    border-radius: 14px;
    padding: 10px;
}

.section-note {
    color: #526b80;
    font-size: 14px;
}

.info-card {
    background: rgba(255,255,255,0.96);
    border: 1px solid #dce7ef;
    padding: 18px;
    border-radius: 14px;
    margin-bottom: 12px;
}

div.stButton > button {
    background: #176b70;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 600;
}

div.stButton > button:hover {
    background: #12565a;
    color: white;
}

/* ===== SIDEBAR INPUT VISIBILITY FIX ===== */

/* Sidebar background */
[data-testid="stSidebar"] {
    background-color: #F1F5F9 !important;
}

/* Sidebar headings and labels */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {
    color: #18344F !important;
}

/* Text input and date input backgrounds */
[data-testid="stSidebar"] input {
    background-color: #FFFFFF !important;
    color: #18344F !important;
    -webkit-text-fill-color: #18344F !important;
    border: 1px solid #CBD5E1 !important;
}

/* Selectbox background and selected value */
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background-color: #FFFFFF !important;
    color: #18344F !important;
    border-color: #CBD5E1 !important;
}

/* Selectbox text */
[data-testid="stSidebar"] [data-baseweb="select"] * {
    color: #18344F !important;
}

/* Dropdown options */
[data-baseweb="popover"] [role="option"] {
    background-color: #FFFFFF !important;
    color: #18344F !important;
}

/* Sidebar slider text */
[data-testid="stSidebar"] [data-testid="stSlider"] {
    color: #18344F !important;
}

/* Sidebar separators */
[data-testid="stSidebar"] hr {
    border-color: #CBD5E1 !important;
}

</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD XGBOOST MODEL
# ==========================================
@st.cache_resource
def load_model_files():
    model = joblib.load(BASE_DIR / "bike_demand_xgb_model.pkl")
    feature_columns = joblib.load(
        BASE_DIR / "bike_demand_xgb_feature_columns.pkl"
    )
    return model, feature_columns

try:
    model, feature_columns = load_model_files()

    if len(feature_columns) != 27:
        st.error("Unexpected feature count. Expected 27 features.")
        st.stop()

except Exception as e:
    st.error("Could not load the XGBoost model files.")
    st.exception(e)
    st.stop()

# ==========================================
# HEADER
# ==========================================
st.markdown("""
<div class="hero">
    <h1>🚲 Bike Rental Demand Analytics</h1>
    <p>
        Intelligent hourly bike rental forecasting using
        Machine Learning and XGBoost.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SIDEBAR INPUTS
# ==========================================
st.sidebar.title("⚙️ Forecast Settings")
st.sidebar.caption("Customize the conditions to estimate rental demand.")

selected_date = st.sidebar.date_input(
    "Select date",
    value=pd.to_datetime("2012-08-15").date(),
    min_value=pd.to_datetime("2011-01-01").date(),
    max_value=pd.to_datetime("2012-12-31").date()
)

selected_hour = st.sidebar.slider(
    "Select hour",
    min_value=0,
    max_value=23,
    value=12,
    format="%d:00"
)

st.sidebar.divider()
st.sidebar.subheader("Calendar Conditions")

season = st.sidebar.selectbox(
    "Season",
    ["spring", "summer", "fall", "winter"]
)

holiday = st.sidebar.selectbox(
    "Holiday?",
    ["No", "Yes"]
)

workingday = st.sidebar.selectbox(
    "Working day?",
    ["No work", "Working Day"]
)

st.sidebar.divider()
st.sidebar.subheader("Weather Conditions")

weather = st.sidebar.selectbox(
    "Weather",
    ["Clear", "Mist", "Light Snow", "Heavy Rain"]
)

temp = st.sidebar.slider(
    "Temperature (0–1)", 0.0, 1.0, 0.5, 0.01
)

atemp = st.sidebar.slider(
    "Feels-like temperature (0–1)", 0.0, 1.0, 0.5, 0.01
)

hum = st.sidebar.slider(
    "Humidity (0–1)", 0.0, 1.0, 0.5, 0.01
)

windspeed = st.sidebar.slider(
    "Windspeed (0–1)", 0.0, 1.0, 0.2, 0.01
)

# ==========================================
# FEATURE ENGINEERING
# ==========================================
def make_features(date_value, hour_value):

    date_value = pd.to_datetime(date_value)

    year_value = date_value.year
    month_value = date_value.month
    day_value = date_value.day

    # Original dataset encoding
    yr = 0 if year_value == 2011 else 1

    # Sunday = 0, Monday = 1, ..., Saturday = 6
    weekday = (date_value.weekday() + 1) % 7

    input_data = {
        "yr": yr,
        "mnth": month_value,
        "hr": hour_value,
        "weekday": weekday,
        "temp": temp,
        "atemp": atemp,
        "hum": hum,
        "windspeed": windspeed,
        "day": day_value,

        "hr_sin": np.sin(2 * np.pi * hour_value / 24),
        "hr_cos": np.cos(2 * np.pi * hour_value / 24),

        "mnth_sin": np.sin(2 * np.pi * month_value / 12),
        "mnth_cos": np.cos(2 * np.pi * month_value / 12),

        "weekday_sin": np.sin(2 * np.pi * weekday / 7),
        "weekday_cos": np.cos(2 * np.pi * weekday / 7),

        "season_fall": int(season == "fall"),
        "season_spring": int(season == "spring"),
        "season_summer": int(season == "summer"),
        "season_winter": int(season == "winter"),

        "holiday_No": int(holiday == "No"),
        "holiday_Yes": int(holiday == "Yes"),

        "workingday_No work": int(workingday == "No work"),
        "workingday_Working Day": int(workingday == "Working Day"),

        "weathersit_Clear": int(weather == "Clear"),
        "weathersit_Heavy Rain": int(weather == "Heavy Rain"),
        "weathersit_Light Snow": int(weather == "Light Snow"),
        "weathersit_Mist": int(weather == "Mist")
    }

    features = pd.DataFrame([input_data])

    return features.reindex(
        columns=feature_columns,
        fill_value=0
    )

# ==========================================
# GENERATE 24-HOUR FORECAST
# ==========================================
hourly_rows = []

for hour_value in range(24):

    features = make_features(selected_date, hour_value)

    predicted_count = model.predict(features)[0]

    hourly_rows.append({
        "Hour": hour_value,
        "Time": f"{hour_value:02d}:00",
        "Predicted Rentals": max(0, round(predicted_count))
    })

hourly_df = pd.DataFrame(hourly_rows)

selected_prediction = int(
    hourly_df.loc[
        hourly_df["Hour"] == selected_hour,
        "Predicted Rentals"
    ].iloc[0]
)

peak_row = hourly_df.loc[
    hourly_df["Predicted Rentals"].idxmax()
]

peak_hour = int(peak_row["Hour"])
peak_demand = int(peak_row["Predicted Rentals"])
daily_total = int(hourly_df["Predicted Rentals"].sum())

# Relative demand category based on this day's hourly forecasts
low_threshold = hourly_df["Predicted Rentals"].quantile(0.33)
high_threshold = hourly_df["Predicted Rentals"].quantile(0.67)

if selected_prediction <= low_threshold:
    demand_level = "Low"
elif selected_prediction <= high_threshold:
    demand_level = "Moderate"
else:
    demand_level = "High"

# ==========================================
# NAVIGATION TABS
# ==========================================
forecast_tab, analytics_tab, model_tab = st.tabs([
    "📊 Forecast Overview",
    "📈 Demand Analytics",
    "🤖 Model Information"
])

# ==========================================
# TAB 1: FORECAST OVERVIEW
# ==========================================
with forecast_tab:

    st.subheader("Today's Demand Overview")

    st.markdown(
        f"<p class='section-note'>Forecast date: {selected_date.strftime('%d %B %Y')}</p>",
        unsafe_allow_html=True
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Selected Hour Demand",
        f"{selected_prediction:,} bikes"
    )

    col2.metric(
        "Peak Demand Time",
        f"{peak_hour:02d}:00"
    )

    col3.metric(
        "Peak Hour Rentals",
        f"{peak_demand:,}"
    )

    col4.metric(
        "Estimated Daily Rentals",
        f"{daily_total:,}"
    )

    st.divider()

    left, right = st.columns([1.5, 1])

    with left:
        st.markdown("### Selected Hour Prediction")

        st.markdown(
            f"""
            <div class="info-card">
                <h2 style="color:#176b70; margin-bottom:5px;">
                    {selected_prediction:,} rentals
                </h2>
                <p style="margin-bottom:5px;">
                    Estimated demand at {selected_hour:02d}:00
                </p>
                <h3 style="color:#176b70;">
                    {demand_level} demand
                </h3>
            </div>
            """,
            unsafe_allow_html=True
        )

        if peak_demand > 0:
            st.progress(
                min(selected_prediction / peak_demand, 1.0),
                text="Selected-hour demand relative to today's peak"
            )

    with right:
        st.markdown("### Forecast Conditions")

        st.write(f"📅 Date: **{selected_date}**")
        st.write(f"🕒 Hour: **{selected_hour:02d}:00**")
        st.write(f"🌤️ Weather: **{weather}**")
        st.write(f"🌡️ Temperature: **{temp:.2f}**")
        st.write(f"💧 Humidity: **{hum:.2f}**")
        st.write(f"💨 Windspeed: **{windspeed:.2f}**")

    st.caption(
        "Demand categories are relative to the 24 hourly predictions "
        "for the selected date and conditions."
    )


# ==========================================
# TAB 2: DEMAND ANALYTICS
# ==========================================
with analytics_tab:

    st.subheader("Hourly Rental Demand Analysis")

    st.caption(
        "Explore predicted bike rental demand across all 24 hours."
    )

    # Identify selected and peak hours
    selected_hour_value = selected_hour
    peak_hour_value = peak_hour

    chart_left, chart_right = st.columns(2)

    # --------------------------------------
    # BAR CHART
    # --------------------------------------
    with chart_left:

        st.markdown("#### Hourly Demand Distribution")

        bar_colors = []

        for hour in hourly_df["Hour"]:

            if hour == peak_hour_value:
                bar_colors.append("#F59E0B")

            elif hour == selected_hour_value:
                bar_colors.append("#0F766E")

            else:
                bar_colors.append("#9BB7CC")

        fig_bar = go.Figure()

        fig_bar.add_trace(
            go.Bar(
                x=hourly_df["Time"],
                y=hourly_df["Predicted Rentals"],
                marker_color=bar_colors,
                marker_line_width=0,
                hovertemplate=(
                    "<b>Time:</b> %{x}<br>"
                    "<b>Predicted rentals:</b> %{y:,}"
                    "<extra></extra>"
                )
            )
        )

        fig_bar.update_layout(
            height=390,
            plot_bgcolor="white",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="Arial",
                color="#18334D",
                size=12
            ),
            margin=dict(l=55, r=20, t=30, b=65),

xaxis=dict(
    title="Hour of the day",
    title_font=dict(color="#18334D", size=13),
    tickfont=dict(color="#526B80", size=11),
    tickangle=-45,
    showgrid=False,
    automargin=True
),
yaxis=dict(
    title="Predicted rentals",
    title_font=dict(color="#18334D", size=13),
    tickfont=dict(color="#526B80", size=11),
    gridcolor="#DCE5ED",
    zeroline=False,
    automargin=True
)

        )
        st.plotly_chart(
    fig_bar,
    use_container_width=True,
    config={"displayModeBar": False}
)

        st.caption(
            "Orange = peak demand | Teal = selected hour"
        )

    # --------------------------------------
    # LINE CHART
    # --------------------------------------
    with chart_right:

        st.markdown("#### Daily Demand Trend")

        fig_line = go.Figure()

        fig_line.add_trace(
            go.Scatter(
                x=hourly_df["Time"],
                y=hourly_df["Predicted Rentals"],
                mode="lines+markers",
                name="Predicted demand",
                line=dict(
                    color="#176B70",
                    width=3
                ),
                marker=dict(
                    size=7,
                    color="#176B70"
                ),
                fill="tozeroy",
                fillcolor="rgba(23,107,112,0.10)",
                hovertemplate=(
                    "<b>Time:</b> %{x}<br>"
                    "<b>Predicted rentals:</b> %{y:,}"
                    "<extra></extra>"
                )
            )
        )

        # Highlight selected hour
        fig_line.add_vline(
            x=f"{selected_hour:02d}:00",
            line_dash="dash",
            line_color="#0F766E",
            line_width=2
        )

        # Highlight peak demand
        fig_line.add_annotation(
            x=f"{peak_hour:02d}:00",
            y=peak_demand,
            text="Peak demand",
            showarrow=True,
            arrowhead=2,
            arrowcolor="#F59E0B",
            font=dict(color="#B45309")
        )

        fig_line.update_layout(
            height=390,
            plot_bgcolor="white",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="Arial",
                color="#18334D",
                size=12
            ),
            margin=dict(l=55, r=20, t=45, b=65),

xaxis=dict(
    title="Hour of the day",
    title_font=dict(color="#18334D", size=13),
    tickfont=dict(color="#526B80", size=11),
    tickangle=-45,
    showgrid=False,
    automargin=True
),
yaxis=dict(
    title="Predicted rentals",
    title_font=dict(color="#18334D", size=13),
    tickfont=dict(color="#526B80", size=11),
    gridcolor="#DCE5ED",
    zeroline=False,
    automargin=True
)

        )

        st.plotly_chart(
            fig_line,
            use_container_width=True
        )

    # --------------------------------------
    # HOURLY FORECAST TABLE
    # --------------------------------------
    st.divider()

    st.markdown("### Detailed Hourly Forecast")

    display_df = hourly_df[[
        "Time",
        "Predicted Rentals"
    ]].copy()

    st.dataframe(
        display_df,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download hourly forecast CSV",
        data=display_df.to_csv(index=False).encode("utf-8"),
        file_name="bike_demand_hourly_forecast.csv",
        mime="text/csv"
    )



# ==========================================
# TAB 3: MODEL INFORMATION
# ==========================================
with model_tab:

    st.subheader("Machine Learning Model Performance")

    st.caption(
        "Comparison of five regression algorithms evaluated "
        "for hourly bike rental demand prediction."
    )

    # --------------------------------------
    # TEST SET COMPARISON
    # --------------------------------------
    model_results = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
            "CatBoost"
        ],
        "R2 Score": [
            0.8450, 0.8755, 0.9033, 0.9110, 0.9160
        ],
        "MAE": [
            57.21, 51.42, 45.32, 42.59, 41.25
        ],
        "RMSE": [
            86.80, 77.81, 68.58, 65.78, 63.91
        ]
    })

    st.markdown("### Held-out Test Set Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Selected Model", "XGBoost")
    col2.metric("Test R²", "0.9110")
    col3.metric("Test MAE", "42.59 bikes")

    st.dataframe(
        model_results.style.format({
            "R2 Score": "{:.4f}",
            "MAE": "{:.2f}",
            "RMSE": "{:.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------
    # MODEL COMPARISON CHART
    # --------------------------------------
    st.markdown("### Model Comparison — R² Score")

    comparison_fig = go.Figure()

    comparison_fig.add_trace(
        go.Bar(
            x=model_results["Model"],
            y=model_results["R2 Score"],
            marker_color=[
                "#A7BBCB",
                "#829FB5",
                "#4E91A0",
                "#176B70",
                "#D69E36"
            ],
            text=model_results["R2 Score"].round(4),
            textposition="outside",
            hovertemplate=(
                "<b>%{x}</b><br>"
                "R² Score: %{y:.4f}"
                "<extra></extra>"
            )
        )
    )

    comparison_fig.update_layout(
        height=400,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
        yaxis=dict(
            title="R² Score",
            range=[0, 1.08],
            gridcolor="#E3EAF0",
            tickfont=dict(color="#526B80")
        ),
        xaxis=dict(
            title="Regression algorithms",
            tickfont=dict(color="#526B80")
        ),
        font=dict(color="#18334D"),
        margin=dict(l=40, r=20, t=35, b=60),
        showlegend=False
    )

    st.plotly_chart(
        comparison_fig,
        use_container_width=True,
        config={"displayModeBar": False}
    )

    st.divider()

    # --------------------------------------
    # CHRONOLOGICAL CROSS VALIDATION
    # --------------------------------------
    st.markdown("### 5-Fold Chronological Cross-Validation")

    st.caption(
        "Average performance across five expanding-window "
        "validation folds using training data only."
    )

    cv_results = pd.DataFrame({
        "Model": [
            "Decision Tree",
            "Random Forest",
            "Gradient Boosting",
            "XGBoost",
            "CatBoost"
        ],
        "Average R²": [
            0.6378, 0.7201, 0.7734, 0.7842, 0.7701
        ],
        "Average MAE": [
            60.96, 54.22, 50.18, 47.37, 48.83
        ],
        "Average RMSE": [
            93.73, 82.02, 72.65, 70.87, 72.76
        ]
    })

    st.dataframe(
        cv_results.style.format({
            "Average R²": "{:.4f}",
            "Average MAE": "{:.2f}",
            "Average RMSE": "{:.2f}"
        }),
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # --------------------------------------
    # MODEL SELECTION EXPLANATION
    # --------------------------------------
    st.markdown("### Why Was XGBoost Selected?")

    st.markdown("""
    <div class="info-card">
        <h3 style="color:#176B70;">XGBoost Regressor</h3>
        <p>
        XGBoost achieved the strongest average performance across
        our five chronological cross-validation folds.
        </p>
        <ul>
            <li>Highest average cross-validation R²: 0.7842</li>
            <li>Lowest average cross-validation MAE: 47.37</li>
            <li>Lowest average cross-validation RMSE: 70.87</li>
        </ul>
        <p>
        CatBoost performed slightly better on the final held-out
        test set, but XGBoost was selected based on its stronger
        average cross-validation results.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "The test set was kept separate from model selection. "
        "Cross-validation results were used to choose the final model."
    )

    st.markdown("### Final Model Configuration")

    st.write("**Algorithm:** XGBoost Regressor")
    st.write("**Training records:** 13,891")
    st.write("**Input features:** 27")
    st.write("**Validation strategy:** 5-fold chronological cross-validation")
    st.write("**Target variable:** cnt (hourly bike rentals)")


# ==========================================
# FOOTER
# ==========================================
st.divider()

st.markdown(
    """
    <div style="text-align:center; padding:12px;">
        <p style="color:#526b80;">
            🚲 Bike Rental Demand Prediction |
            Machine Learning Portfolio Project |
            Powered by XGBoost
        </p>
    </div>
    """,
    unsafe_allow_html=True
)
