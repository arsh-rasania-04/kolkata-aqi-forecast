import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))
from predict import Forecaster

st.set_page_config(page_title="Kolkata AQI Forecaster", layout="wide")

COLORS = {
    "Good": "#00b050", "Satisfactory": "#92d050", "Moderate": "#e6b800",
    "Poor": "#ff9900", "Very Poor": "#e60000", "Severe": "#800000",
}
ADVICE = {
    "Good": "Air quality is fine. Enjoy outdoor activities.",
    "Satisfactory": "Sensitive people may feel minor breathing discomfort.",
    "Moderate": "People with asthma, heart or lung disease should limit prolonged outdoor exertion.",
    "Poor": "Avoid prolonged outdoor activity; sensitive groups should stay indoors.",
    "Very Poor": "Avoid outdoor activity. A mask (N95) is advisable if you must go out.",
    "Severe": "Stay indoors and keep activity levels low.",
}


@st.cache_resource
def get_forecaster():
    return Forecaster()  # loads models and replay data once


@st.cache_data
def get_forecast(as_of_iso):
    return get_forecaster().forecast(as_of_iso)


def category_of(aqi):
    from predict import category
    return category(aqi)


fc = get_forecaster()

st.title("Kolkata AQI Forecaster")
st.caption("Station: Victoria Memorial · 24-hour AQI forecast from an LSTM ensemble")

# --- sidebar: only times with a complete 7-day input window are selectable
# --- sidebar: only times with a complete 7-day input window are selectable
valid = fc.valid
dates = sorted({t.date() for t in valid})
st.sidebar.header("Forecast from")
day = st.sidebar.selectbox("Date", dates, index=len(dates) - 1, key="day")
hour_options = sorted(t.hour for t in valid if t.date() == day)
hour = st.sidebar.selectbox(
    "Hour", hour_options, index=len(hour_options) - 1,
    format_func=lambda h: f"{h:02d}:00",
    key=f"hour_{day}",  # one widget per date, so a new date never reuses a stale hour
)
as_of = pd.Timestamp(day) + pd.Timedelta(hours=hour)
st.sidebar.info(
    "This is a replay of Sep-Dec 2025, a period the models never saw in training. "
    "Only times with 7 days of complete input data can be selected."
)

res = get_forecast(as_of.isoformat())
st.subheader(f"Forecast issued {as_of:%d %b %Y, %H:%M}")
f = pd.DataFrame(res["forecast"])
f["time"] = pd.to_datetime(f["time"])
hist = fc.df["aqi_clean"].loc[as_of - pd.Timedelta(hours=72): as_of]

last = res["last_observed_aqi"]
last_cat = category_of(last)
peak_row = f.loc[f["forecast"].idxmax()]
end_row = f.iloc[-1]

def badge(col, cat):
    col.markdown(f"<span style='color:{COLORS[cat]}'>●</span> {cat}",
                 unsafe_allow_html=True)


c1, c2, c3 = st.columns(3)
c1.metric("Last observed AQI", f"{last:.0f}")
badge(c1, last_cat)
c2.metric("Forecast in 24 h", f"{end_row['forecast']:.0f}")
badge(c2, end_row["category"])
c3.metric("Peak in next 24 h", f"{peak_row['forecast']:.0f}")
c3.caption(f"at {peak_row['time'].strftime('%H:%M')}")

ORDER = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
peak_cat = category_of(peak_row["forecast"])
worst = max([last_cat, end_row["category"], peak_cat], key=ORDER.index)
st.markdown(f"**Advisory ({worst}):** {ADVICE[worst]}")
st.caption("Based on the worst of: current AQI, forecast peak, and the forecast 24 h from now.")

# --- chart
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist.index, y=hist.values, name="Observed (past 72 h)",
                         line=dict(color="#9aa0a6", width=2)))
fig.add_trace(go.Scatter(x=f["time"], y=f["forecast"], name="LSTM forecast",
                         line=dict(color="#1f77b4", width=3)))
fig.add_trace(go.Scatter(x=f["time"], y=f["persistence"], name="Persistence baseline",
                         line=dict(color="#888", dash="dash")))
if f["actual"].notna().any():
    fig.add_trace(go.Scatter(x=f["time"], y=f["actual"], name="Actual",
                             line=dict(color="#2ca02c", width=2)))
fig.add_shape(type="line", x0=as_of, x1=as_of, y0=0, y1=1, yref="paper",
              line=dict(color="#aaa", dash="dot"))
fig.update_layout(height=450, yaxis_title="AQI", margin=dict(l=10, r=10, t=30, b=10),
                  legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, use_container_width=True)

if f["actual"].isna().all():
    st.warning("No observed data exists after this time in the replay, "
               "so this forecast cannot be verified here.")
else:
    mask = f["actual"].notna()
    mae_m = (f.loc[mask, "forecast"] - f.loc[mask, "actual"]).abs().mean()
    mae_p = (f.loc[mask, "persistence"] - f.loc[mask, "actual"]).abs().mean()
    st.caption(f"For this single forecast: model MAE {mae_m:.1f} vs persistence MAE {mae_p:.1f}. "
               "One window is noisy; see the overall results below.")

with st.expander("About the model and its limits"):
    st.markdown(
        "- On the held-out Sep-Dec 2025 test period, the 24 h MAE was **21.1** for the "
        "model ensemble vs **22.1** for the persistence baseline (about 4.5% better).\n"
        "- CPCB AQI is a smoothed index, so persistence is a strong baseline; "
        "gains are small at short horizons.\n"
        "- Seasonal calendar features were removed after the model over-predicted "
        "winter 2024 (distribution shift).\n"
        "- Data: CPCB hourly AQI + Open-Meteo weather, single station."
    )

with st.expander("Forecast table"):
    st.dataframe(f.rename(columns={"time": "Time"}), use_container_width=True)