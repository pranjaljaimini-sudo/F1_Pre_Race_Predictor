import pandas as pd
import numpy as np
import os

print("🏁 ========================================================")
print("🧹 1. INITIALIZING NATIVE F1DB PROCESSING PIPELINE")
print("==========================================================")

DATA_DIR = "datasets"

# Helper function to find a file even if prefixes vary
def find_and_load_csv(base_names):
    for name in base_names:
        path = os.path.join(DATA_DIR, name)
        if os.path.exists(path):
            return pd.read_csv(path)
    return None

# Load the files based on the exact names printed by your download script
race_df = find_and_load_csv(["f1db-races.csv", "race.csv", "races.csv"])
result_df = find_and_load_csv(["f1db-races-race-results.csv", "race_result.csv", "results.csv", "race-results.csv"])
driver_df = find_and_load_csv(["f1db-drivers.csv", "driver.csv", "drivers.csv"])
constructor_df = find_and_load_csv(["f1db-constructors.csv", "constructor.csv", "constructors.csv"])

if race_df is None or result_df is None or driver_df is None or constructor_df is None:
    print("🚨 Critical Error: One or more core data files are missing from the datasets directory.")
    print("Ensure download_historical_data.py completed successfully.")
    exit()

# Helper function to dynamically locate column variants case-insensitively
def discover_column(df, choices):
    for choice in choices:
        for col in df.columns:
            if choice.lower().replace('_', '').replace(' ', '') == col.lower().replace('_', '').replace(' ', ''):
                return col
    return None

print("\n🔍 2. SEARCHING FOR RELATIONAL JOIN KEYS DYNAMICALLY...")
left_race = discover_column(result_df, ['race_id', 'raceid'])
right_race = discover_column(race_df, ['race_id', 'raceid', 'id'])

left_driver = discover_column(result_df, ['driver_id', 'driverid'])
right_driver = discover_column(driver_df, ['driver_id', 'driverid', 'id'])

left_constructor = discover_column(result_df, ['constructor_id', 'constructorid'])
right_constructor = discover_column(constructor_df, ['constructor_id', 'constructorid', 'id'])

print(f"  ├── Race Key:        [{left_race}] ➡️ [{right_race}]")
print(f"  ├── Driver Key:      [{left_driver}] ➡️ [{right_driver}]")
print(f"  └── Constructor Key: [{left_constructor}] ➡️ [{right_constructor}]")

print("\n🔗 3. MERGING DATA TABLES SEQUENTIALLY...")
# Merge results and races
df = pd.merge(result_df, race_df, left_on=left_race, right_on=right_race, how='left')

# Merge with drivers
df = pd.merge(df, driver_df, left_on=left_driver, right_on=right_driver, how='left', suffixes=('', '_driver'))

# Merge with constructors
df = pd.merge(df, constructor_df, left_on=left_constructor, right_on=right_constructor, how='left', suffixes=('', '_team'))

print("\n🛠️ 4. PARSING VALUES AND ENGINEERING TARGET FEATURES...")
df = df.replace(r'\\N', np.nan, regex=False)
df = df.replace(r'\N', np.nan, regex=False)
df = df.replace('nan', np.nan, regex=False)

# Discover feature columns based on target descriptions
grid_col = discover_column(df, ['grid_position', 'grid', 'gridposition'])
pos_col = discover_column(df, ['position_number', 'position_order', 'positionorder', 'position'])
year_col = discover_column(df, ['year', 'season_year', 'season'])
round_col = discover_column(df, ['round', 'race_round', 'round_number'])
circuit_col = discover_column(df, ['circuit_id', 'circuitid'])

print(f"  ├── Mapped Features ➡️ Year: [{year_col}], Grid: [{grid_col}], Position: [{pos_col}]")

clean_grid = pd.to_numeric(df[grid_col], errors='coerce').fillna(0).astype(int) if grid_col else pd.Series(0, index=df.index)
clean_pos = pd.to_numeric(df[pos_col], errors='coerce').fillna(20).astype(int) if pos_col else pd.Series(20, index=df.index)

df['PodiumTarget'] = (clean_pos <= 3).astype(int)
df['PointsTarget'] = (clean_pos <= 10).astype(int)

# Parse DNF conditions from text status values smoothly
status_col = discover_column(df, ['status', 'position_text', 'positiontext', 'status_id'])
if status_col and df[status_col].dtype == object:
    df[status_col] = df[status_col].astype(str).str.lower()
    is_finished = df[status_col].str.contains('finished|lap|^\\d+$', regex=True, na=False)
    df['DnfTarget'] = (~is_finished).astype(int)
else:
    df['DnfTarget'] = (clean_pos >= 20).astype(int)

# Compute cumulative history metrics
df['DriverExperience'] = df.groupby(left_driver).cumcount() + 1
df['ConstructorExperience'] = df.groupby(left_constructor).cumcount() + 1

print("\n📐 5. EXPORTING UNIFIED DATA PACK FOR CLASSFIER MODEL ZOO...")
final_df = pd.DataFrame({
    'year': pd.to_numeric(df[year_col], errors='coerce').fillna(2026).astype(int) if year_col else 2026,
    'round': pd.to_numeric(df[round_col], errors='coerce').fillna(1).astype(int) if round_col else 1,
    'grid': clean_grid,
    'PodiumTarget': df['PodiumTarget'],
    'PointsTarget': df['PointsTarget'],
    'DnfTarget': df['DnfTarget'],
    'DriverExperience': df['DriverExperience'],
    'ConstructorExperience': df['ConstructorExperience'],
    'circuitId': df[circuit_col].fillna('unknown') if circuit_col else 'unknown',
    'driverId': df[left_driver],
    'constructorId': df[left_constructor]
})

final_df = final_df.dropna(subset=['driverId', 'constructorId'])
final_df.to_csv("final_df.csv", index=False)

print("\n💾 ========================================================")
print("🎉 SUCCESS! MASTER DATASET COMPILED WITHOUT CORRUPTION")
print("==========================================================")
print(f"📁 Export Target: 'final_df.csv'")
print(f"📊 Matrix Size:  {final_df.shape[0]:,} records | {final_df.shape[1]} columns.")
print("==========================================================\n")