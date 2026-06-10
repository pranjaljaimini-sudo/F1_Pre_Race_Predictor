import os
import urllib.request
import zipfile
import shutil

DATASET_DIR = "datasets"
ZIP_URL = "https://github.com/f1db/f1db/releases/download/v2026.5.1/f1db-csv.zip"
ZIP_FILE = "f1db_csv.zip"

# Completely wipe the directory to clear old corrupted files
if os.path.exists(DATASET_DIR):
    shutil.rmtree(DATASET_DIR)
os.makedirs(DATASET_DIR, exist_ok=True)

print("🏁 ========================================================")
print("📡 1. DOWNLOADING PRISTINE NATIVE F1DB ARCHIVE")
print("==========================================================")

try:
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    req = urllib.request.Request(ZIP_URL, headers=headers)
    
    with urllib.request.urlopen(req) as response, open(ZIP_FILE, 'wb') as out_file:
        shutil.copyfileobj(response, out_file)
    print("📥 Package successfully downloaded.")
    
    print("\n🔓 2. EXTRACTING RAW TABLES WITHOUT RENAME MODIFICATIONS...")
    with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
        for member in zip_ref.infolist():
            if member.is_dir():
                continue
            
            # Extract filename and ensure it's a base CSV table
            filename = os.path.basename(member.filename)
            if filename.endswith('.csv'):
                target_path = os.path.join(DATASET_DIR, filename)
                
                # Extract file directly without renaming it
                with zip_ref.open(member) as source_file, open(target_path, 'wb') as dest_file:
                    shutil.copyfileobj(source_file, dest_file)

    if os.path.exists(ZIP_FILE):
        os.remove(ZIP_FILE)
        
    print("\n🎉 SUCCESS! Your 'datasets/' directory is populated with uncorrupted files:")
    print("------------------------------------------------------------------")
    for file in sorted(os.listdir(DATASET_DIR)):
        print(f"  └── {file}")
            
except Exception as e:
    print(f"🚨 Download pipeline failed: {e}")