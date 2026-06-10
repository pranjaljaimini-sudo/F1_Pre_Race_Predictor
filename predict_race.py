import pandas as pd
import numpy as np
import joblib
import os

print("🏁 ========================================================")
print("🔮 F1 PRE-RACE LIVE PREDICTION ENGINE (2026 SEASON)")
print("==========================================================")

MODEL_FILE = "f1_podium_predictor.pkl"

if not os.path.exists(MODEL_FILE):
    print(f"🚨 Error: '{MODEL_FILE}' not found! Run 'python train_f1_classifiers.py' first.")
    exit()

# Load the trained Random Forest binary
model = joblib.load(MODEL_FILE)

# Setup a mock scenario for an upcoming 2026 Grand Prix starting grid
# Features expected by model: ['year', 'round', 'grid', 'DriverExperience', 'ConstructorExperience']
mock_grid_data = {
    'Driver': ['Max Verstappen', 'Lando Norris', 'Charles Leclerc', 'Lewis Hamilton', 'George Russell'],
    'year': [2026, 2026, 2026, 2026, 2026],
    'round': [5, 5, 5, 5, 5],
    'grid': [1, 2, 3, 4, 5],  # Top 5 qualifying spots
    'DriverExperience': [190, 110, 130, 340, 110],  # Approximate race starts
    'ConstructorExperience': [400, 950, 1080, 1080, 320]
}

# Convert mock data into a DataFrame matching training features
input_df = pd.DataFrame(mock_grid_data)
feature_columns = ['year', 'round', 'grid', 'DriverExperience', 'ConstructorExperience']

print("🧠 Computing probabilistic predictive variations across the grid...")
# Calculate the probability arrays (Column 0 = No Podium, Column 1 = Podium)
probabilities = model.predict_proba(input_df[feature_columns])[:, 1]

# Attach predictions back to our layout
input_df['PodiumProbability'] = probabilities * 100

# Sort drivers by highest probability
predictions_df = input_df[['Driver', 'grid', 'PodiumProbability']].sort_values(by='PodiumProbability', ascending=False)

print("\n📊 AI PREDICTED PODIUM PROBABILITIES:")
print("----------------------------------------------------------")
for idx, row in enumerate(predictions_df.itertuples(), 1):
    print(f" {idx}. {row.Driver:<16} | Started P{row.grid} | Podium Chance: {row.PodiumProbability:.1f}%")
print("==========================================================\n")