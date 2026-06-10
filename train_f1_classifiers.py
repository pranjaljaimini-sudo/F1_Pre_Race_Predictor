import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

print("🏁 ========================================================")
print("🤖 1. INITIALIZING F1 PREDICTIVE MACHINE LEARNING PIPELINE")
print("==========================================================")

DATA_FILE = "final_df.csv"

if not os.path.exists(DATA_FILE):
    print(f"🚨 Error: '{DATA_FILE}' not found! Run 'python process_historical_data.py' first to create it.")
    exit()

# Load the master training matrix
df = pd.read_csv(DATA_FILE)
print(f"📊 Successfully loaded {df.shape[0]:,} historical race records.")

print("\n🧠 2. PREPARING FEATURES AND SCORING TARGETS...")

# Define features (X) and target label (y)
# We will train the model to predict if a driver finishes on the Podium (Top 3)
features = ['year', 'round', 'grid', 'DriverExperience', 'ConstructorExperience']
X = df[features]
y = df['PodiumTarget']

# Handle any last-minute missing values safely
X = X.fillna(0)

# Split data: 80% for training history, 20% for testing prediction accuracy
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"   └── Training Set Size: {X_train.shape[0]:,} rows")
print(f"   └── Testing Set Size:  {X_test.shape[0]:,} rows")

print("\n🏎️ 3. TRAINING RANDOM FOREST CLASSIFIER MODEL...")
# Initialize a Random Forest model (an ensemble of decision trees)
model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)
print("✅ Model training complete!")

print("\n📊 4. EVALUATING PERFORMANCE METRICS...")
# Generate predictions on the test set
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"📈 Overall Prediction Accuracy: {accuracy * 100:.2f}%")
print("\n📋 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=["No Podium", "Podium Finish"]))

print("\n💾 5. EXPORTING TRAINED MODEL BINARY...")
# Save the model to a file so it can be used instantly in an app or dashboard
MODEL_FILE = "f1_podium_predictor.pkl"
joblib.dump(model, MODEL_FILE)
print(f"🎉 SUCCESS! Saved trained predictive binary to: '{MODEL_FILE}'")
print("==========================================================\n")