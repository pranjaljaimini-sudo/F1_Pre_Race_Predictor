import streamlit as st
import pandas as pd
import pickle

st.set_page_config(page_title="F1 Pre-Race Strategy Desk", layout="wide")

# Custom UI Styles
st.markdown("""
    <style>
        .metric-container {
            background-color: #161A25;
            padding: 15px;
            border-radius: 6px;
            border: 1px solid #2A3246;
            text-align: center;
        }
        .metric-title { font-size: 12px; color: #8A99AD; text-transform: uppercase; letter-spacing: 1.5px; }
        .metric-stat { font-size: 32px; font-weight: bold; color: #00FFC4; margin-top: 5px; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 1. LOAD PREDICTIVE MODELS
# ==========================================
@st.cache_resource
def load_models():
    with open('f1_predictive_models.pkl', 'rb') as f:
        return pickle.load(f)

models = load_models()

# ==========================================
# 2. APPLICATION CONTROLS & SIDEBAR
# ==========================================
st.title("🏁 Formula 1 Pre-Race Strategy Desk")
st.markdown("Leveraging historical baseline classifiers to evaluate Grand Prix entry risk configurations and finish windows.")

st.sidebar.header("📋 Grand Prix Configurations")
venue = st.sidebar.selectbox("Select Grand Prix Circuit Location", ["Monaco GP", "Silverstone", "Monza", "Spa-Francorchamps", "Yas Marina"])
weather = st.sidebar.radio("Track Condition Profile", ["Dry Asphalt Track", "Variable / Mixed Conditions", "Heavy Rain / Wet Track"])

weather_map = {"Dry Asphalt Track": 0, "Variable / Mixed Conditions": 1, "Heavy Rain / Wet Track": 2}

st.sidebar.markdown("---")
st.sidebar.header("🏎️ Target Competitor Input Matrix")
grid = st.sidebar.slider("Starting Grid Position", 1, 20, 1)
driver_standings = st.sidebar.slider("Current Driver Championship Position", 1, 20, 3)
constructor_standings = st.sidebar.slider("Current Team Championship Position", 1, 10, 2)
qualifying_gap = st.sidebar.slider("Qualifying Time Delta Behind Pole (Seconds)", 0.0, 4.0, 0.15, step=0.01)
is_home = st.sidebar.checkbox("Is this the Driver's Home Grand Prix?")
reliability = st.sidebar.slider("Constructor Machine Mechanical Reliability Rating", 0.50, 1.00, 0.95, step=0.01)

# ==========================================
# 3. RUN MODEL PREDICTIONS
# ==========================================
# Compile vector entry matching the training features layout
input_vector = pd.DataFrame([{
    'GridPosition': grid,
    'DriverStandingsPos': driver_standings,
    'ConstructorStandingsPos': constructor_standings,
    'QualifyingDelta': qualifying_gap,
    'WeatherFactor': weather_map[weather],
    'IsHomeRace': 1 if is_home else 0,
    'ConstructorReliability': reliability
}])

# Extract exact probability matrices
prob_podium = models['podium'].predict_proba(input_vector)[0][1] * 100
prob_points = models['points'].predict_proba(input_vector)[0][1] * 100
prob_dnf = models['dnf'].predict_proba(input_vector)[0][1] * 100

# Basic logic override to align outputs logically
if grid > 15 and prob_podium > prob_points:
    prob_podium = prob_points * 0.1

# ==========================================
# 4. MONITORING HUD PRESENTATION
# ==========================================
st.subheader(f"🔮 2023 Championship Archive Report: {venue}")
st.markdown(f"**Track Conditions:** `{weather}` | **Data Registry:** `2023 Historical Baseline` | **Timeline View:** `3-Year Retrospective` ")

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Podium Probability</div>
            <div class="metric-stat" style="color: #FFB000;">{prob_podium:.1f}%</div>
        </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">Top 10 Points Probability</div>
            <div class="metric-stat">{prob_points:.1f}%</div>
        </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
        <div class="metric-container">
            <div class="metric-title">DNF / Retiring Structural Risk Index</div>
            <div class="metric-stat" style="color: #FF1801;">{prob_dnf:.1f}%</div>
        </div>
    """, unsafe_allow_html=True)

st.write("")
st.write("")

# Strategic breakdown report card
st.subheader("📋 AI Strategic Verdict")
if prob_dnf > 40:
    st.error("🚨 **CRITICAL RISK:** High DNF profile detected. Advise mechanical checks before execution.")
elif grid <= 3 and prob_podium > 60:
    st.success("🏆 **FRONT-RUNNER PROFILE:** High probability of trophy verification. Excellent track placement indicators.")
else:
    st.info("⚖️ **MIDFIELD MATRIX:** Stable competitive indicators. Points position highly viable with alternate strategy layouts.")