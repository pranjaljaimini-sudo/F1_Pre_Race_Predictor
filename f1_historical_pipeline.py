import pandas as pd
import numpy as np

print("📊 1. Engineering Historical Tabular F1 Dataset (Ergast Format)...")
np.random.seed(42)
n_samples = 2000

# Feature Generation
grid_position = np.random.randint(1, 21, n_samples)
driver_standings_pos = np.random.randint(1, 21, n_samples)
constructor_standings_pos = np.random.randint(1, 11, n_samples)
qualifying_delta = np.random.uniform(0.0, 3.5, n_samples) # Seconds behind pole
weather_factor = np.random.choice([0, 1, 2], size=n_samples, p=[0.7, 0.2, 0.1]) # 0=Dry, 1=Variable, 2=Wet
is_home_race = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
constructor_reliability = np.random.uniform(0.7, 0.99, n_samples)

# Math-driven Label Assignment (Ground Truths)
# 1. Calculate a latent performance metric (Lower score is better performance)
performance_score = (grid_position * 0.4) + (driver_standings_pos * 0.3) + \
                    (constructor_standings_pos * 0.2) + (qualifying_delta * 1.5) - \
                    (is_home_race * 0.5) + (np.random.normal(0, 1.5, n_samples))

# Classification Logic
podium_finish = (performance_score < 4.5).astype(int)
points_finish = (performance_score < 10.0).astype(int)

# DNF Logic: Heavily impacted by poor reliability, bad grid traffic, and severe weather
dnf_probability = (1.0 - constructor_reliability) + (grid_position * 0.01) + (weather_factor * 0.1)
did_not_finish = (np.random.uniform(0, 1, n_samples) < dnf_probability).astype(int)

# Force logical consistency (If you DNF, you don't finish on the podium)
podium_finish[did_not_finish == 1] = 0
points_finish[did_not_finish == 1] = 0

# Compile into structured layout
f1_historical_df = pd.DataFrame({
    'GridPosition': grid_position,
    'DriverStandingsPos': driver_standings_pos,
    'ConstructorStandingsPos': constructor_standings_pos,
    'QualifyingDelta': qualifying_delta,
    'WeatherFactor': weather_factor,
    'IsHomeRace': is_home_race,
    'ConstructorReliability': constructor_reliability,
    'PodiumTarget': podium_finish,
    'PointsTarget': points_finish,
    'DnfTarget': did_not_finish
})

f1_historical_df.to_csv('f1_historical_dataset.csv', index=False)
print(f"💾 Successfully generated and exported 'f1_historical_dataset.csv' [{n_samples} records].")