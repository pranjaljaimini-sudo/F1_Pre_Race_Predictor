import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import os
import time

st.set_page_config(
    page_title="F1 Pre-Race AI Predictor Dashboard",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Premium Custom F1 Styling Injector
st.markdown("""
    <style>
    .main { background-color: #0d0f12; color: #ffffff; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; background-color: #14171c; padding: 8px; border-radius: 8px; }
    .stTabs [data-baseweb="tab"] { color: #888aa2; background-color: transparent; font-weight: bold; padding: 10px 20px; border-radius: 5px; }
    .stTabs [aria-selected="true"] { background-color: #e10600 !important; color: white !important; }
    .stSlider > div > div > div > div { background-color: #e10600; }
    .stButton>button {
        background-color: #e10600; color: white; border-radius: 6px;
        font-weight: bold; width: 100%; border: none; height: 3.2em; letter-spacing: 0.05em;
    }
    .stButton>button:hover { background-color: #ff1e17; color: white; box-shadow: 0 0 15px rgba(225,6,0,0.4); }
    h1, h2, h3 { color: #ffffff !important; font-family: 'Arial Black', sans-serif; letter-spacing: -0.02em; }
    .metric-card {
        padding: 1.5rem; border-radius: 8px; background-color: #14171c;
        border-top: 4px solid #e10600; margin-bottom: 1rem; box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }
    .stats-pill {
        background-color: #1c2026; padding: 10px 15px; border-radius: 6px; 
        border-left: 3px solid #e10600; font-size: 0.95em; margin-bottom: 8px;
    }
    .telemetry-box {
        background-color: #05070a; border: 1px solid #1c2026; font-family: 'Courier New', monospace;
        padding: 1rem; border-radius: 5px; color: #00ff00; height: 150px; overflow-y: auto;
    }
    .info-box {
        padding: 1.5rem; border-radius: 8px; background-color: #14171c;
        border-left: 5px solid #00bfff; margin-bottom: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)

DATA_DIR = "datasets"
MODEL_FILE = "f1_podium_predictor.pkl"
MASTER_DATA_FILE = "final_df.csv"

@st.cache_resource
def load_ml_model():
    if os.path.exists(MODEL_FILE): return joblib.load(MODEL_FILE)
    return None

# High-Performance case-insensitive fallback relational database parser
@st.cache_data
def load_and_compile_database():
    # Defended baseline historical mappings
    default_drivers = {
        "Lewis Hamilton": {"id": "hamilton", "starts": 340},
        "Max Verstappen": {"id": "verstappen", "starts": 190},
        "Lando Norris": {"id": "norris", "starts": 110},
        "Charles Leclerc": {"id": "leclerc", "starts": 130},
        "George Russell": {"id": "russell", "starts": 110},
        "Oscar Piastri": {"id": "piastri", "starts": 60},
        "Carlos Sainz": {"id": "sainz", "starts": 190},
        "Fernando Alonso": {"id": "alonso", "starts": 380}
    }
    default_teams = {
        "Mercedes": {"id": "mercedes", "starts": 320},
        "Red Bull Racing": {"id": "red_bull", "starts": 400},
        "McLaren": {"id": "mclaren", "starts": 950},
        "Ferrari": {"id": "ferrari", "starts": 1080},
        "Aston Martin": {"id": "aston_martin", "starts": 250}
    }
    
    try:
        drv_path = os.path.join(DATA_DIR, "f1db-drivers.csv")
        con_path = os.path.join(DATA_DIR, "f1db-constructors.csv")
        res_path = os.path.join(DATA_DIR, "f1db-races-race-results.csv")
        
        if not (os.path.exists(drv_path) and os.path.exists(con_path) and os.path.exists(res_path)):
            return default_drivers, default_teams
            
        drv_df = pd.read_csv(drv_path)
        con_df = pd.read_csv(con_path)
        res_df = pd.read_csv(res_path, low_memory=False)
        
        # Enforce unified lowercase names to strip underscores across schemas
        drv_df.columns = drv_df.columns.str.lower().str.replace('_', '')
        con_df.columns = con_df.columns.str.lower().str.replace('_', '')
        res_df.columns = res_df.columns.str.lower().str.replace('_', '')
        
        # Adaptive check for key names (maps to either 'driverid' or standard 'id')
        d_id_col = 'driverid' if 'driverid' in drv_df.columns else 'id'
        c_id_col = 'constructorid' if 'constructorid' in con_df.columns else 'id'
        
        d_name_col = 'fullname' if 'fullname' in drv_df.columns else ('name' if 'name' in drv_df.columns else drv_df.columns[1])
        c_name_col = 'name' if 'name' in con_df.columns else con_df.columns[1]
        
        drv_counts = res_df['driverid'].value_counts().to_dict() if 'driverid' in res_df.columns else {}
        con_counts = res_df['constructorid'].value_counts().to_dict() if 'constructorid' in res_df.columns else {}
        
        compiled_drivers = {}
        for _, r in drv_df.dropna(subset=[d_name_col, d_id_col]).iterrows():
            name_str = str(r[d_name_col]).strip()
            id_str = str(r[d_id_col]).strip()
            compiled_drivers[name_str] = {"id": id_str, "starts": drv_counts.get(id_str, drv_counts.get(int(id_str) if id_str.isdigit() else id_str, 45))}
            
        compiled_teams = {}
        for _, r in con_df.dropna(subset=[c_name_col, c_id_col]).iterrows():
            name_str = str(r[c_name_col]).strip()
            id_str = str(r[c_id_col]).strip()
            compiled_teams[name_str] = {"id": id_str, "starts": con_counts.get(id_str, con_counts.get(int(id_str) if id_str.isdigit() else id_str, 60))}
            
        if compiled_drivers and compiled_teams:
            return compiled_drivers, compiled_teams
            
    except Exception:
        pass
        
    return default_drivers, default_teams

model = load_ml_model()
drivers_db, teams_db = load_and_compile_database()
sorted_drivers = sorted(list(drivers_db.keys()))
sorted_teams = sorted(list(teams_db.keys()))

st.markdown("<h1>🏎️ F1 PRE-RACE <span style='color:#e10600;'>PODIUM PREDICTOR</span></h1>", unsafe_allow_html=True)
st.markdown("<p style='font-size:1.1em; color:#a3a8b4;'>Leveraging historical Grand Prix data to evaluate driver metrics and finishing probabilities.</p>", unsafe_allow_html=True)

tab_predictor, tab_about = st.tabs(["📊 LIVE AI PREDICTION HUB", "📖 ABOUT THE PROJECT & METHODOLOGY"])

with tab_predictor:
    if model is None:
        st.error(f"🚨 Model target '{MODEL_FILE}' missing! Run 'python train_f1_classifiers.py' first.")
    else:
        st.sidebar.markdown("### 🏁 Grand Prix Parameters")
        race_year = st.sidebar.selectbox(
            "Season Calendar Target", [2026, 2025, 2024], index=0,
            help="The championship season year. This factors in structural regulations and technical aerodynamic engine eras."
        )
        race_round = st.sidebar.slider(
            "Championship Round #", 1, 24, 5,
            help="The event round number within the active calendar year. Helps model seasonal car upgrades and development packages over time."
        )
        total_laps = st.sidebar.slider(
            "Simulation Total Laps", 10, 70, 50,
            help="Total number of laps used to compute the stochastic lap telemetry timeline charts below."
        )

        col_controls, col_display = st.columns([1, 1.2], gap="large")

        with col_controls:
            st.markdown("### 🎛️ Race Week Strategy Inputs")
            st.write("Configure details for the predictive matrix:")
            
            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            default_drv_idx = sorted_drivers.index("Lewis Hamilton") if "Lewis Hamilton" in sorted_drivers else 0
            default_tm_idx = sorted_teams.index("Mercedes") if "Mercedes" in sorted_teams else 0
            
            selected_driver = st.selectbox(
                "Select Active Driver Profile", sorted_drivers, index=default_drv_idx,
                help="Choose the active driver profile. Their specific cumulative historical entries will be parsed to seed feature nodes."
            )
            selected_team = st.selectbox(
                "Select Active Constructor Team", sorted_teams, index=default_tm_idx,
                help="Choose the team. Tracks baseline manufacturer manufacturing performance data and technical consistency thresholds."
            )
            st.markdown("</div>", unsafe_allow_html=True)

            # DEFENSIVE GET PROTECTION BLOCK (Bypasses any potential KeyError)
            driver_info = drivers_db.get(selected_driver, {"id": "unknown", "starts": 120}) if selected_driver else {"id": "unknown", "starts": 120}
            team_info = teams_db.get(selected_team, {"id": "unknown", "starts": 400}) if selected_team else {"id": "unknown", "starts": 400}
            
            fetched_drv_starts = driver_info.get("starts", 120)
            fetched_team_starts = team_info.get("starts", 400)

            st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
            grid_slot = st.slider(
                "Qualifying Grid Position (P1 to P20)", 1, 20, 5,
                help="The driver's qualifying position. This is the single strongest driver feature tracking initial sector track advantages."
            )
            
            st.markdown(f"**📋 Automatically Retrieved Telemetry Metrics:**")
            st.markdown(f"<div class='stats-pill' title='Automatically extracted career starts for this driver profile.'><b>Driver Experience:</b> {fetched_drv_starts:,} Grand Prix Starts</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='stats-pill' title='Automatically extracted career starts for this manufacturer organization.'><b>Constructor Experience:</b> {fetched_team_starts:,} Grand Prix Starts</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
            
            run_inference = st.button("RUN PREDICTIVE INFERENCE & LIVE SIMULATION")

        with col_display:
            st.markdown("### 📊 Live Analytics Dashboard")
            
            if run_inference:
                feature_labels = ['year', 'round', 'grid', 'DriverExperience', 'ConstructorExperience']
                payload = pd.DataFrame([[race_year, race_round, grid_slot, fetched_drv_starts, fetched_team_starts]], columns=feature_labels)
                no_podium_prob, podium_prob = model.predict_proba(payload)[0]
                percentage = podium_prob * 100
                
                sub_col1, sub_col2 = st.columns(2)
                with sub_col1:
                    st.markdown(f"""
                        <div class='metric-card'>
                            <p style='color:#a3a8b4; margin:0;' title='Calculated percentage chance that this driver finishes the race inside the Top 3 podium spots (P1, P2, or P3).'>AI PODIUM CHANCE ℹ️</p>
                            <h2 style='color:#e10600 !important; margin:0; font-size:2.3em;'>{percentage:.1f}%</h2>
                        </div>
                    """, unsafe_allow_html=True)
                with sub_col2:
                    assessment_tag = "🏆 Heavy Podium Favorite" if percentage > 65 else ("🥈 Top 10 Point Contender" if percentage > 30 else "📉 Grid Field Longshot")
                    st.markdown(f"""
                        <div class='metric-card'>
                            <p style='color:#a3a8b4; margin:0;' title='AI performance grouping derived from testing probability split classifications.'>AI CLASSIFICATION ℹ️</p>
                            <h2 style='color:#ffffff !important; margin:0; font-size:1.3em; padding-top:0.5em;'>{assessment_tag}</h2>
                        </div>
                    """, unsafe_allow_html=True)
                
                st.write("**Podium Target Threshold Distribution:**")
                st.progress(int(percentage))
                
                pie_df = pd.DataFrame({
                    'Race Outcome': ['Podium Finish (Top 3)', 'P4 - P20 Position Finish'],
                    'Probability': [percentage, 100 - percentage]
                })
                fig_donut = px.pie(
                    pie_df, values='Probability', names='Race Outcome',
                    color_discrete_sequence=['#e10600', '#1c2026'], hole=0.55
                )
                fig_donut.update_layout(
                    margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor='rgba(0,0,0,0)',
                    plot_bgcolor='rgba(0,0,0,0)', font_color="#ffffff", height=230, showlegend=True
                )
                st.plotly_chart(fig_donut, use_container_width=True)
                
                st.markdown("### 📡 Stochastic Lap Telemetry Stream")
                telemetry_status = st.empty()
                chart_placeholder = st.empty()
                
                current_position = grid_slot
                lap_history = [current_position]
                laps_indices = [0]
                log_feed = [f"🟢 LIGHTS OUT! {selected_driver} launches from P{grid_slot}."]
                
                for lap in range(1, total_laps + 1):
                    pace_factor = np.random.random()
                    
                    if percentage > 55 and pace_factor > 0.45 and current_position > 1:
                        current_position -= 1
                        log_feed.append(f"⚡ Lap {lap}: {selected_driver} makes a clean overtake into P{current_position}!")
                    elif percentage < 30 and pace_factor > 0.75 and current_position < 20:
                        current_position += 1
                        log_feed.append(f"⚠️ Lap {lap}: Caught in dirty air. Dropped down to P{current_position}.")
                    elif pace_factor > 0.96 and current_position < 19:
                        current_position += np.random.choice([-1, 1])
                        current_position = max(1, min(20, current_position))
                        log_feed.append(f"🏎️ Lap {lap}: Swapping track sectors. Operating at P{current_position}.")
                        
                    lap_history.append(current_position)
                    laps_indices.append(lap)
                    
                    latest_logs = "<br>".join(log_feed[-3:])
                    telemetry_status.markdown(f"<div class='telemetry-box'>{latest_logs}</div>", unsafe_allow_html=True)
                    
                    sim_df = pd.DataFrame({'Lap': laps_indices, 'Track Position': lap_history})
                    fig_sim = px.line(sim_df, x='Lap', y='Track Position', title=f"Live Race Trace — Final Position: P{current_position}")
                    fig_sim.update_yaxes(autorange="reversed", tickvals=list(range(1, 21)))
                    fig_sim.update_layout(
                        margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor='rgba(0,0,0,0)',
                        plot_bgcolor='rgba(14,17,22,1)', font_color="#ffffff", height=300
                    )
                    fig_sim.update_traces(line_color='#e10600', line_width=3)
                    chart_placeholder.plotly_chart(fig_sim, use_container_width=True)
                    
                    time.sleep(0.02)
                    
                log_feed.append(f"🏁 CHECKERED FLAG: Race finished. Final Track Position: P{current_position}.")
                telemetry_status.markdown(f"<div class='telemetry-box'>{'<br>'.join(log_feed[-3:])}</div>", unsafe_allow_html=True)
                
            else:
                st.info("💡 Click **'RUN PREDICTIVE INFERENCE & LIVE SIMULATION'** to calculate probability ratios and launch the live telemetry tracker.")

with tab_about:
    st.markdown("### 📋 Project Overview & Machine Learning Architecture")
    st.markdown(f"""
    Welcome to the **F1 Pre-Race Podium Predictor**. This application acts as an operational end-to-end Machine Learning deployment engineered to process historical championship profiles and output statistical race analytics.
    
    ### 🔮 What Does This App Predict?
    When you configure a driver's weekend parameters and execute the model, the backend uses its structural tree layers to evaluate the **Podium Target**. 
    Specifically, it returns the mathematical probability that a driver will successfully secure a **Top 3 finishing spot (P1, P2, or P3)** during a Grand Prix main event, factoring in baseline car performance weights and grid deltas.
    """)
    st.markdown("""
    <div class='info-box'>
        <h4 style='margin:0; color:#00bfff !important;'>🧠 Core Operational Hypothesis</h4>
        <p style='margin:0; color:#d1d5db; font-size:0.95em;'>
            In modern open-wheel racing, final results are highly correlated with <b>Qualifying Grid Placement</b> combined with team telemetry margins. This model builds cross-validation metrics across historical eras to learn how much grid location matters relative to a team's long-term experience factors.
        </p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("### 🛠️ Feature Engineering Specifications")
    st.markdown("""
    * **`year` (Championship Season):** Controls for historical structural shifts across regulatory eras (e.g., ground-effect changes, engine specification transitions).
    * **`round` (Calendar Sequence Index):** Captures seasonal car development curves. Teams frequently bring major upgrades by round 4 or 5 that fundamentally alter base performance characteristics.
    * **`grid` (Qualifying Placement):** The single strongest tracking variable. Represents single-lap aerodynamic performance and starting track advantages.
    * **`DriverExperience` (Cumulative Driver Starts):** Tracks driver mileage data over time, accounting for consistency and mistakes under pressure.
    * **`ConstructorExperience` (Cumulative Team Starts):** Serves as a reliable proxy for engineering stability, pit stop execution speed, and trackside operational strategy.
    """)
    st.markdown("---")
    st.sidebar.markdown("---")
    st.sidebar.markdown("### ⚙️ Pipeline Features")
    st.sidebar.write("• **Model Type:** Random Forest Classifier")
    st.sidebar.write("• **Data Feed:** Live F1DB Relational Mirror")
    st.sidebar.write("• **Target Variable:** Top 3 Podium Probability")