# Indian City Air Quality Research Dashboard

This Streamlit application presents the final historical research outputs for:

**A Distributed and Leakage-Aware Framework for Spatiotemporal Air Quality Hotspot Detection and Next-Day Pollution Risk Classification in Indian Cities**

## Run locally

1. Install Python 3.10 or newer.
2. Extract this folder.
3. Open a terminal in this folder.
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Start Streamlit:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload this folder to a GitHub repository.
2. Open https://share.streamlit.io/
3. Select the repository and branch.
4. Set the app file path to `app.py`.
5. Deploy.

## Data included

The `data/` directory contains the historical city-day dataset, hotspot ranking, strict cross-city pooled metrics, out-of-fold predictions, linear-regression comparison, past-only hotspot ranking, Stage 6B hotspot associations, Stage 6C2 primary partial correlations and Stage 6C3 Ahmedabad-excluded sensitivity results.

## Important interpretation limits

- This is a historical research dashboard, not a live AQI monitoring service.
- It does not generate a current next-day forecast or retrain models.
- Hotspot scores are relative analytical priorities, not health-risk probabilities.
- Map points are approximate city-centre coordinates, not monitoring-station locations.
- City-level associations are descriptive and not causal.
- AQI values are shown as recorded in the archive; the dashboard does not independently certify CPCB AQI calculations.


## Next-day prediction module

The app includes an additional **Next-day prediction** page. It trains a Random Forest
regressor and classifier from lagged AQI and calendar features. For a selected city,
it predicts the calendar day immediately after that city's latest available observation.
The page also reports a chronological holdout evaluation, recent input observations,
and category probability scores.

The bundled city-day dataset ends on 1 July 2020. Therefore, without an updated complete
`city_day.csv` uploaded in the page, the displayed prediction is historical (the day
after the selected city's last record), not a forecast for the current date. To obtain
a current next-day estimate, upload an updated historical dataset containing recent
observations and the required columns: `City`, `Date`, `AQI`, and `AQI_Bucket`.

This dashboard model is an additional operational demonstration. It is not the same
as the models or strict out-of-fold results reported in the research paper. It uses
past AQI only and does not incorporate weather forecasts or future pollutant inputs.
