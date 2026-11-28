
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score

# --------------------------- Configuration ---------------------------
ROOT = Path(__file__).parent
DATA = ROOT / "data"
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
CATEGORY_COLORS = {
    "Good": "#2e7d32", "Satisfactory": "#8bc34a", "Moderate": "#fdd835",
    "Poor": "#fb8c00", "Very Poor": "#e53935", "Severe": "#7b1fa2"
}
AQI_BANDS = [
    (0, 50, "Good"), (50, 100, "Satisfactory"), (100, 200, "Moderate"),
    (200, 300, "Poor"), (300, 400, "Very Poor"), (400, 500, "Severe")
]

st.set_page_config(
    page_title="Indian City Air Quality | Research Dashboard",
    page_icon="🌫️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: rgba(120,120,120,.07); padding: 12px; border-radius: 10px;}
.small-note {font-size: .86rem; color: #777;}
</style>
""", unsafe_allow_html=True)

# --------------------------- Data loading ----------------------------
@st.cache_data(show_spinner=False)
def load_csv(filename, dates=None):
    path = DATA / filename
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    for col in (dates or []):
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

daily = load_csv("city_day.csv", ["Date"])
hotspots = load_csv("hotspots.csv")
metrics = load_csv("crosscity_metrics.csv")
oof = load_csv("oof_predictions.csv", ["Predictor_Date", "Target_Date"])
linear = load_csv("linear_regression.csv")
past_only = load_csv("T03_Stage6B_PastOnly_Ranking.csv")
associations = load_csv("T05_Stage6B_Hotspot_Associations.csv")
partial = load_csv("T07_Stage6C2_Primary_Correlation.csv")
sensitivity = load_csv("T08_Stage6C3_Ahmedabad_Sensitivity.csv")

required = {
    "city_day.csv": daily,
    "hotspots.csv": hotspots,
    "crosscity_metrics.csv": metrics,
    "oof_predictions.csv": oof
}
missing = [name for name, frame in required.items() if frame.empty]
if missing:
    st.error("Required dashboard data files are missing: " + ", ".join(missing))
    st.stop()

# Normalize and validate expected columns.
daily["City"] = daily["City"].astype(str).str.strip()
daily["AQI"] = pd.to_numeric(daily["AQI"], errors="coerce")
daily = daily.dropna(subset=["City", "Date", "AQI"]).copy()
hotspots["Hotspot_Rank"] = pd.to_numeric(hotspots["Hotspot_Rank"], errors="coerce")
hotspots["Integrated_Hotspot_Score"] = pd.to_numeric(
    hotspots["Integrated_Hotspot_Score"], errors="coerce"
)
oof["Actual_AQI"] = pd.to_numeric(oof["Actual_AQI"], errors="coerce")
oof["Predicted_AQI"] = pd.to_numeric(oof["Predicted_AQI"], errors="coerce")
oof["City"] = oof["City"].astype(str).str.strip()


# ------------------- Next-day prediction utilities -------------------
AQI_CLASS_ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

@st.cache_data(show_spinner=False)
def make_nextday_supervised(frame):
    """
    Create leakage-safe one-day-ahead rows.
    Features for target date t use AQI values only through t-1.
    Missing calendar days remain missing; no interpolation is performed.
    """
    parts = []
    data = frame[["City", "Date", "AQI", "AQI_Bucket"]].copy()
    data["City"] = data["City"].astype(str).str.strip()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")
    data["AQI"] = pd.to_numeric(data["AQI"], errors="coerce")
    data = data.dropna(subset=["City", "Date", "AQI", "AQI_Bucket"])

    for city, group in data.groupby("City"):
        group = group.sort_values("Date").drop_duplicates("Date", keep="last")
        series = group.set_index("Date")["AQI"].asfreq("D")
        target = group.set_index("Date")["AQI_Bucket"].asfreq("D")
        idx = series.index

        feat = pd.DataFrame(index=idx)
        feat["City"] = city
        feat["lag_1"] = series.shift(1)
        feat["lag_2"] = series.shift(2)
        feat["lag_3"] = series.shift(3)
        feat["lag_7"] = series.shift(7)
        feat["rolling_mean_3"] = series.shift(1).rolling(3, min_periods=1).mean()
        feat["rolling_mean_7"] = series.shift(1).rolling(7, min_periods=1).mean()
        feat["rolling_std_7"] = series.shift(1).rolling(7, min_periods=2).std()
        feat["day_of_week"] = idx.dayofweek
        feat["month"] = idx.month
        feat["day_of_year_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
        feat["day_of_year_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
        feat["target_AQI"] = series
        feat["target_class"] = target
        feat["Target_Date"] = idx
        parts.append(feat.reset_index(drop=True))

    if not parts:
        return pd.DataFrame()
    result = pd.concat(parts, ignore_index=True)
    return result

def encode_nextday_features(frame, columns=None):
    X = frame.drop(columns=["target_AQI", "target_class", "Target_Date"], errors="ignore")
    X = pd.get_dummies(X, columns=["City"], dtype=float)
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X


# --------------------------- Sidebar ---------------------------------
st.sidebar.title("Dashboard navigation")
page = st.sidebar.radio(
    "Select a section",
    ["Overview", "Hotspot map & ranking", "City explorer",
     "Next-day prediction", "Forecast evaluation", "Hotspot–forecastability", "Data & methodology"]
)
st.sidebar.markdown("---")
st.sidebar.caption("Historical research dashboard • India • 2015–2020")
st.sidebar.caption("This application does not provide live AQI readings or operational alerts.")

# --------------------------- Header ----------------------------------
st.title("🌫️ Air Quality Hotspots and Next-Day AQI Risk")
st.caption(
    "A distributed and leakage-aware framework for spatiotemporal hotspot detection "
    "and next-day pollution risk classification in Indian cities"
)

# --------------------------- Overview --------------------------------
if page == "Overview":
    start = daily["Date"].min()
    end = daily["Date"].max()
    city_count = daily["City"].nunique()
    poor_share = daily["AQI_Bucket"].isin(["Poor", "Very Poor", "Severe"]).mean() * 100
    top_city = hotspots.sort_values("Hotspot_Rank").iloc[0]["City"]

    a, b, c, d = st.columns(4)
    a.metric("City-day observations", f"{len(daily):,}")
    b.metric("Cities", f"{city_count}")
    c.metric("Poor-or-worse days", f"{poor_share:.1f}%")
    d.metric("Highest-ranked hotspot", str(top_city))

    st.markdown(f"**Observation period:** {start:%d %b %Y} – {end:%d %b %Y}")
    st.info(
        "All values shown are from the final historical research outputs. "
        "The dashboard is an analytical presentation layer, not a live monitoring service."
    )

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Daily mean AQI across included cities")
        national = daily.groupby("Date", as_index=False)["AQI"].mean()
        national["30-day rolling mean"] = national["AQI"].rolling(30, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=national["Date"], y=national["AQI"], mode="lines",
            name="Daily cross-city mean", line=dict(width=1, color="#78909c")
        ))
        fig.add_trace(go.Scatter(
            x=national["Date"], y=national["30-day rolling mean"], mode="lines",
            name="30-day rolling mean", line=dict(width=2.5, color="#d84315")
        ))
        fig.update_layout(height=390, yaxis_title="Mean AQI", hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    with right:
        st.subheader("AQI category composition")
        counts = daily["AQI_Bucket"].value_counts().reindex(CATEGORIES).fillna(0)
        fig = px.bar(
            x=counts.index, y=counts.values, color=counts.index,
            color_discrete_map=CATEGORY_COLORS,
            labels={"x": "AQI category", "y": "City-days"}
        )
        fig.update_layout(showlegend=False, height=390)
        st.plotly_chart(fig, width="stretch")

    st.subheader("Five highest-ranked integrated hotspots")
    top = hotspots.sort_values("Hotspot_Rank").head(5)
    st.dataframe(
        top[["Hotspot_Rank", "City", "Integrated_Hotspot_Score", "Mean_AQI"]]
        .round(2), width="stretch", hide_index=True
    )

# ----------------------- Hotspot map & ranking -----------------------
elif page == "Hotspot map & ranking":
    st.subheader("Integrated hotspot geography")
    st.caption(
        "Map positions use approximate city-centre coordinates from the project outputs, "
        "not air-quality monitoring-station coordinates."
    )
    mapdata = hotspots.dropna(subset=["Latitude", "Longitude"]).copy()
    fig = px.scatter_map(
        mapdata, lat="Latitude", lon="Longitude",
        size="Integrated_Hotspot_Score", color="Integrated_Hotspot_Score",
        hover_name="City",
        hover_data={
            "Hotspot_Rank": True, "Mean_AQI": ":.2f",
            "Integrated_Hotspot_Score": ":.2f",
            "Latitude": False, "Longitude": False
        },
        color_continuous_scale="YlOrRd", size_max=25, zoom=3.3,
        center={"lat": 22.5, "lon": 79.0}, map_style="open-street-map"
    )
    fig.update_layout(height=600, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, width="stretch")

    st.subheader("National integrated hotspot ranking")
    st.dataframe(
        hotspots.sort_values("Hotspot_Rank").round(3),
        width="stretch", hide_index=True
    )

    if not past_only.empty:
        st.subheader("Leakage-free historical hotspot ranking")
        st.caption(
            "Past-only scores use observations strictly before 8 December 2019. "
            "Only the 23 cities with sufficient pre-cutoff history are included."
        )
        st.dataframe(
            past_only.sort_values("Leakage_Free_Hotspot_Rank").round(3),
            width="stretch", hide_index=True
        )

# --------------------------- City explorer ---------------------------
elif page == "City explorer":
    city_list = sorted(daily["City"].dropna().unique())
    default_city = "Delhi" if "Delhi" in city_list else city_list[0]
    city = st.selectbox("Choose a city", city_list, index=city_list.index(default_city))
    sub = daily[daily["City"] == city].sort_values("Date")

    m1, m2, m3 = st.columns(3)
    m1.metric("Observed city-days", f"{len(sub):,}")
    m2.metric("Mean AQI", f"{sub['AQI'].mean():.1f}")
    m3.metric("Median AQI", f"{sub['AQI'].median():.1f}")

    st.subheader(f"Daily AQI history — {city}")
    fig = go.Figure()
    for low, high, label in AQI_BANDS:
        fig.add_hrect(y0=low, y1=high, fillcolor=CATEGORY_COLORS[label],
                      opacity=0.10, line_width=0, annotation_text=label,
                      annotation_position="top left")
    fig.add_trace(go.Scatter(
        x=sub["Date"], y=sub["AQI"], mode="lines",
        name="Observed AQI", line=dict(color="#263238", width=1.2)
    ))
    fig.update_layout(height=480, yaxis_title="AQI", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("AQI category distribution")
    shares = sub["AQI_Bucket"].value_counts(normalize=True).reindex(CATEGORIES).fillna(0) * 100
    fig = px.bar(
        x=shares.index, y=shares.values, color=shares.index,
        color_discrete_map=CATEGORY_COLORS,
        labels={"x": "AQI category", "y": "Share of observed days (%)"}
    )
    fig.update_layout(showlegend=False, height=330)
    st.plotly_chart(fig, width="stretch")

    pollutants = [c for c in ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"] if c in sub.columns]
    if pollutants:
        st.subheader("Available pollutant observations")
        pollutant = st.selectbox("Pollutant", pollutants)
        psub = sub.dropna(subset=[pollutant])
        fig = px.line(psub, x="Date", y=pollutant, title=f"{pollutant} over time")
        fig.update_layout(height=330)
        st.plotly_chart(fig, width="stretch")

    st.download_button(
        "Download selected city's observations",
        sub.to_csv(index=False).encode("utf-8"),
        file_name=f"{city.lower().replace(' ', '_')}_daily_aqi.csv",
        mime="text/csv"
    )

# ------------------------ Forecast evaluation -----------------------
elif page == "Next-day prediction":
    st.subheader("Next-day AQI prediction from previous observations")
    st.write(
        "Select a city to estimate its AQI and AQI category for the calendar day "
        "immediately after its latest available observation. The models use lagged "
        "AQI values and calendar features; they do not use future pollutant measurements."
    )

    st.warning(
        "The bundled dataset ends on 1 July 2020. Without a newer uploaded dataset, "
        "this page produces a historical demonstration for the day after the selected "
        "city's last available record—not a forecast for today in 2026."
    )

    uploaded_history = st.file_uploader(
        "Optional: upload an updated complete city_day.csv",
        type=["csv"],
        help="The file must contain City, Date, AQI and AQI_Bucket columns. Include historical rows as well as the latest observations."
    )

    prediction_data = daily.copy()
    if uploaded_history is not None:
        try:
            uploaded_df = pd.read_csv(uploaded_history)
            needed = {"City", "Date", "AQI", "AQI_Bucket"}
            if not needed.issubset(uploaded_df.columns):
                st.error("Uploaded file must contain: City, Date, AQI and AQI_Bucket.")
                st.stop()
            prediction_data = uploaded_df.copy()
            prediction_data["Date"] = pd.to_datetime(prediction_data["Date"], errors="coerce")
            prediction_data["AQI"] = pd.to_numeric(prediction_data["AQI"], errors="coerce")
            prediction_data = prediction_data.dropna(subset=["City", "Date", "AQI", "AQI_Bucket"])
            prediction_data["City"] = prediction_data["City"].astype(str).str.strip()
            st.success(
                f"Uploaded history loaded: {len(prediction_data):,} rows; "
                f"latest date {prediction_data['Date'].max():%d %b %Y}."
            )
        except Exception as exc:
            st.error(f"Could not read uploaded dataset: {exc}")
            st.stop()

    city_options = sorted(prediction_data["City"].dropna().astype(str).unique())
    if not city_options:
        st.error("No valid city observations are available.")
        st.stop()

    chosen_city = st.selectbox("Select city", city_options, index=city_options.index("Delhi") if "Delhi" in city_options else 0)

    supervised = make_nextday_supervised(prediction_data)
    if supervised.empty:
        st.error("Unable to construct next-day training rows from this dataset.")
        st.stop()

    feature_cols = [
        "lag_1", "lag_2", "lag_3", "lag_7",
        "rolling_mean_3", "rolling_mean_7", "rolling_std_7",
        "day_of_week", "month", "day_of_year_sin", "day_of_year_cos"
    ]
    train_all = supervised.dropna(subset=["target_AQI", "target_class", "lag_1"]).copy()
    train_all = train_all.dropna(subset=feature_cols)
    if len(train_all) < 100:
        st.error("Not enough valid lagged observations to train the next-day model (minimum 100 rows).")
        st.stop()

    city_history = prediction_data[prediction_data["City"] == chosen_city].copy()
    city_history = city_history.sort_values("Date").drop_duplicates("Date", keep="last")
    last_row = city_history.iloc[-1]
    last_date = pd.Timestamp(last_row["Date"])
    forecast_date = last_date + pd.Timedelta(days=1)

    # Prevent cross-city temporal leakage: when a selected city has an earlier
    # final observation than other cities, do not train on any target date
    # later than this city's forecast origin.
    train_all = train_all[train_all["Target_Date"] <= last_date].copy()
    if len(train_all) < 100:
        st.error("Insufficient historical training rows available up to this city's forecast origin.")
        st.stop()

    # Build one prediction row for the next calendar day using only prior AQI.
    city_series = city_history.set_index("Date")["AQI"].asfreq("D")
    if pd.isna(city_series.loc[last_date]):
        st.error("The latest AQI value for this city is missing.")
        st.stop()

    prior = city_series.loc[:last_date]
    if len(prior) < 2 or pd.isna(prior.iloc[-1]):
        st.error("Insufficient consecutive historical AQI observations for this city.")
        st.stop()

    pred_row = pd.DataFrame([{
        "City": chosen_city,
        "lag_1": prior.iloc[-1],
        "lag_2": prior.iloc[-2] if len(prior) >= 2 else np.nan,
        "lag_3": prior.iloc[-3] if len(prior) >= 3 else np.nan,
        "lag_7": prior.iloc[-7] if len(prior) >= 7 else np.nan,
        "rolling_mean_3": prior.tail(3).mean(),
        "rolling_mean_7": prior.tail(7).mean(),
        "rolling_std_7": prior.tail(7).std(),
        "day_of_week": forecast_date.dayofweek,
        "month": forecast_date.month,
        "day_of_year_sin": np.sin(2 * np.pi * forecast_date.dayofyear / 365.25),
        "day_of_year_cos": np.cos(2 * np.pi * forecast_date.dayofyear / 365.25)
    }])
    # Permit early records with unavailable longer lags only if the model
    # can receive finite values; use recent available AQI statistics as fallback.
    pred_row["lag_2"] = pred_row["lag_2"].fillna(pred_row["lag_1"])
    pred_row["lag_3"] = pred_row["lag_3"].fillna(pred_row["lag_1"])
    pred_row["lag_7"] = pred_row["lag_7"].fillna(pred_row["rolling_mean_7"])
    pred_row["rolling_std_7"] = pred_row["rolling_std_7"].fillna(0)

    # Chronological validation: train on earlier target dates, evaluate on
    # the latest 20% of dates. Then refit on all available historical rows.
    unique_dates = np.sort(train_all["Target_Date"].dropna().unique())
    split_idx = max(1, int(len(unique_dates) * 0.8))
    if split_idx >= len(unique_dates):
        st.error("Not enough distinct target dates for a chronological validation split.")
        st.stop()
    cutoff = pd.Timestamp(unique_dates[split_idx])
    tr = train_all[train_all["Target_Date"] < cutoff].copy()
    te = train_all[train_all["Target_Date"] >= cutoff].copy()

    Xtr = encode_nextday_features(tr)
    Xte = encode_nextday_features(te, Xtr.columns)
    Xpred = encode_nextday_features(pred_row, Xtr.columns)
    ytr_reg, yte_reg = tr["target_AQI"], te["target_AQI"]
    ytr_cls, yte_cls = tr["target_class"].astype(str), te["target_class"].astype(str)

    if ytr_cls.nunique() < 2:
        st.error("The chronological training portion contains fewer than two AQI classes.")
        st.stop()

    with st.spinner("Training and validating the next-day models..."):
        reg_eval = RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, max_features=0.9,
            random_state=42, n_jobs=-1
        )
        cls_eval = RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
        reg_eval.fit(Xtr, ytr_reg)
        cls_eval.fit(Xtr, ytr_cls)
        val_pred = reg_eval.predict(Xte)
        val_class = cls_eval.predict(Xte)

        reg_final = RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, max_features=0.9,
            random_state=42, n_jobs=-1
        )
        cls_final = RandomForestClassifier(
            n_estimators=250, min_samples_leaf=3, max_features="sqrt",
            class_weight="balanced_subsample", random_state=42, n_jobs=-1
        )
        Xall = encode_nextday_features(train_all)
        Xforecast = encode_nextday_features(pred_row, Xall.columns)
        reg_final.fit(Xall, train_all["target_AQI"])
        cls_final.fit(Xall, train_all["target_class"].astype(str))
        predicted_aqi = float(reg_final.predict(Xforecast)[0])
        predicted_class = str(cls_final.predict(Xforecast)[0])
        probabilities = cls_final.predict_proba(Xforecast)[0]
        probability_table = pd.DataFrame({
            "AQI category": cls_final.classes_,
            "Predicted probability": probabilities
        }).sort_values("Predicted probability", ascending=False)

    st.markdown("---")
    st.subheader(f"Prediction for {chosen_city}")
    st.caption(
        f"Forecast target date: {forecast_date:%A, %d %B %Y} · "
        f"Last observed date: {last_date:%d %B %Y}"
    )
    k1, k2, k3 = st.columns(3)
    k1.metric("Predicted AQI", f"{predicted_aqi:.1f}")
    k2.metric("Predicted AQI category", predicted_class)
    top_probability = float(probability_table.iloc[0]["Predicted probability"])
    k3.metric("Top-class model probability", f"{top_probability:.1%}")

    st.subheader("Recent observations used")
    recent = city_history.tail(14)[["Date", "AQI", "AQI_Bucket"]].sort_values("Date")
    st.dataframe(recent, width="stretch", hide_index=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=recent["Date"], y=recent["AQI"], mode="lines+markers",
        name="Observed AQI"
    ))
    fig.add_hline(y=predicted_aqi, line_dash="dash", line_color="#d84315",
                  annotation_text=f"Predicted next-day AQI: {predicted_aqi:.1f}")
    fig.update_layout(height=380, yaxis_title="AQI", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("AQI category probabilities")
    figp = px.bar(
        probability_table, x="AQI category", y="Predicted probability",
        color="AQI category", color_discrete_map=CATEGORY_COLORS,
        text=probability_table["Predicted probability"].map(lambda x: f"{x:.1%}")
    )
    figp.update_layout(height=350, yaxis_tickformat=".0%", showlegend=False)
    st.plotly_chart(figp, width="stretch")

    st.subheader("Chronological holdout performance")
    c1, c2, c3 = st.columns(3)
    c1.metric("Validation AQI MAE", f"{mean_absolute_error(yte_reg, val_pred):.2f}")
    c2.metric("Validation AQI RMSE", f"{np.sqrt(mean_squared_error(yte_reg, val_pred)):.2f}")
    c3.metric("Validation Macro-F1", f"{f1_score(yte_cls, val_class, average='macro', zero_division=0):.3f}")
    st.caption(
        f"Validation uses target dates from {cutoff:%d %b %Y} onward; "
        "the final prediction model is refitted on all available historical rows."
    )

    with st.expander("Model inputs and interpretation"):
        st.write(
            "Inputs: previous-day AQI, AQI lags (2, 3 and 7 days), trailing "
            "3-/7-day AQI means, 7-day standard deviation, city identity and "
            "calendar features. No future pollutant measurements are used."
        )
        st.write(
            "The numeric AQI estimate is produced by a Random Forest regressor. "
            "The AQI category and its probabilities are produced by a separate "
            "Random Forest classifier trained on the historical AQI_Bucket labels."
        )
        st.write(
            "The probability is a model score, not a calibrated health-risk probability. "
            "This is an additional dashboard model and must not be confused with the "
            "paper's previously reported strict out-of-fold model results."
        )

elif page == "Forecast evaluation":
    st.subheader("Strict pooled cross-city, future-time evaluation")
    st.caption(
        "Out-of-fold predictions cover 4,878 target-day records across 26 cities "
        "(8 December 2019–1 July 2020). Metrics are historical evaluation results, "
        "not forecasts generated at the time this dashboard is opened."
    )

    cols = ["Feature_Set", "Model", "Observations", "Cities", "Accuracy",
            "Macro_F1", "Weighted_F1", "Balanced_Accuracy", "MAE", "RMSE", "R2"]
    display_metrics = metrics[[c for c in cols if c in metrics.columns]].copy()
    if not linear.empty:
        extra = linear[linear["Design"].astype(str).str.contains(
            "Strict cross-city", case=False, na=False
        )]
        extra = extra[[c for c in cols if c in extra.columns]]
        display_metrics = pd.concat([display_metrics, extra], ignore_index=True)
    st.dataframe(display_metrics.round(4), width="stretch", hide_index=True)

    model_names = sorted(oof["Model"].dropna().unique())
    feature_names = sorted(oof["Feature_Set"].dropna().unique())
    selected_model = st.selectbox(
        "Model", model_names,
        index=model_names.index("CatBoost") if "CatBoost" in model_names else 0
    )
    selected_feature = st.selectbox(
        "Feature configuration", feature_names,
        index=feature_names.index("AQI_Assisted") if "AQI_Assisted" in feature_names else 0
    )
    selected = oof[
        (oof["Model"] == selected_model) &
        (oof["Feature_Set"] == selected_feature)
    ].copy()

    city = st.selectbox("City for observed-versus-predicted trace",
                        sorted(selected["City"].dropna().unique()))
    trace = selected[selected["City"] == city].sort_values("Target_Date")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=trace["Target_Date"], y=trace["Actual_AQI"],
        name="Observed next-day AQI", mode="lines"
    ))
    fig.add_trace(go.Scatter(
        x=trace["Target_Date"], y=trace["Predicted_AQI"],
        name=f"{selected_model} prediction", mode="lines"
    ))
    fig.update_layout(height=430, yaxis_title="AQI", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

    st.subheader("Prediction record explorer")
    st.dataframe(
        trace[["Predictor_Date", "Target_Date", "Actual_AQI",
               "Predicted_AQI", "Actual_Class", "Predicted_Class"]]
        .round(2), width="stretch", hide_index=True
    )
    st.download_button(
        "Download selected prediction trace",
        trace.to_csv(index=False).encode("utf-8"),
        file_name=f"{city}_{selected_model}_{selected_feature}_oof.csv",
        mime="text/csv"
    )

# --------------------- Hotspot–forecastability -----------------------
elif page == "Hotspot–forecastability":
    st.subheader("Historical hotspot intensity and forecasting performance")
    st.caption(
        "The association analysis uses 23 cities with pre-cutoff hotspot scores. "
        "Partial correlations control for log-transformed pre-cutoff historical "
        "observation count. Associations are descriptive, not causal."
    )

    if not associations.empty:
        models = sorted(associations["Model"].dropna().unique())
        features = sorted(associations["Feature_Set"].dropna().unique())
        model = st.selectbox("Model for association table", models)
        feature = st.selectbox("Feature set", features)
        sub = associations[
            (associations["Model"] == model) &
            (associations["Feature_Set"] == feature)
        ]
        st.dataframe(sub.round(4), width="stretch", hide_index=True)

    if not partial.empty:
        st.subheader("Primary partial Spearman correlations — 23 cities")
        st.dataframe(partial.round(4), width="stretch", hide_index=True)

        chart = partial.copy()
        chart["Significant after FDR"] = chart[
            "Corrected_FDR_Significant_005"
        ].astype(str)
        fig = px.bar(
            chart, x="Metric", y="Partial_Spearman_Rho",
            color="Significant after FDR",
            error_y=chart["Bootstrap_CI_Upper"] - chart["Partial_Spearman_Rho"],
            error_y_minus=chart["Partial_Spearman_Rho"] - chart["Bootstrap_CI_Lower"],
            hover_data=["Corrected_FDR_P", "Cities"]
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray")
        fig.update_layout(height=420, yaxis_title="Partial Spearman correlation")
        st.plotly_chart(fig, width="stretch")

    if not sensitivity.empty:
        with st.expander("Ahmedabad-excluded sensitivity analysis (22 cities)"):
            st.dataframe(sensitivity.round(4), width="stretch", hide_index=True)
            st.caption(
                "A change in statistical significance after excluding Ahmedabad "
                "does not establish that Ahmedabad caused the change."
            )

# ------------------------ Data & methodology -------------------------
elif page == "Data & methodology":
    st.subheader("Dataset and scope")
    st.markdown("""
    - Historical city-day AQI and pollutant observations for 26 Indian cities.
    - Observation period: 1 January 2015 to 1 July 2020.
    - The strict pooled cross-city evaluation uses out-of-fold predictions
      for the future target period beginning 8 December 2019.
    - The leakage-free hotspot association analysis uses historical data
      strictly before 8 December 2019 and includes 23 eligible cities.
    - Three cities (Aizawl, Ernakulam and Kochi) are not included in the
      past-only hotspot association sample because of insufficient
      pre-cutoff history; they remain part of the 26-city forecasting
      evaluation.
    """)

    st.subheader("Interpretation and limitations")
    st.warning(
        "This is a historical research dashboard, not a live AQI service, "
        "not a clinical/public-health risk calculator, and not an alerting system."
    )
    st.markdown("""
    - Hotspot scores are relative analytical priority scores, not probabilities
      of health risk.
    - Map points represent approximate city-centre coordinates, not monitoring
      station locations.
    - AQI values are presented as recorded in the research archive; this app
      does not independently recompute or certify CPCB AQI.
    - Extreme AQI values are retained in the primary analysis and should not
      automatically be interpreted as errors or verified measurements.
    - Model evaluation results are historical out-of-fold results. This
      application does not retrain a model or generate a current next-day forecast.
    - City-level associations do not establish causality.
    """)

    st.subheader("Download source tables")
    for filename in sorted(p.name for p in DATA.glob("*.csv")):
        content = (DATA / filename).read_bytes()
        st.download_button(
            label=f"Download {filename}",
            data=content,
            file_name=filename,
            mime="text/csv",
            key=f"download_{filename}"
        )

st.markdown("---")
st.caption(
    "Research dashboard | Historical data and final project outputs | "
    "For research and educational use"
)
