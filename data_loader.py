from pathlib import Path
from urllib.request import urlopen
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_PATH = DATA_DIR / "Indian_House_Price_Dataset.csv"
DATA_URL = "https://raw.githubusercontent.com/riyasingla121/house-price-prediction-eda/main/Indian_House_Price_Dataset.csv"

REQUIRED = ["City","Property_Type","BHK","Size_sqft","Property_Age","Furnishing_Status","Parking","Metro_Distance_km","School_Distance_km","Hospital_Distance_km","Location_Rating","Amenities_Score","Price"]

def ensure_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        try:
            with urlopen(DATA_URL, timeout=45) as response:
                DATA_PATH.write_bytes(response.read())
        except Exception as exc:
            raise RuntimeError("Dataset download failed. Download the CSV from the source link in README.md and save it as data/Indian_House_Price_Dataset.csv. Details: " + str(exc)) from exc
    return DATA_PATH

def load_dataset():
    df = pd.read_csv(ensure_dataset())
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    df = df[REQUIRED].copy()
    numeric = ["BHK","Size_sqft","Property_Age","Parking","Metro_Distance_km","School_Distance_km","Hospital_Distance_km","Location_Rating","Amenities_Score","Price"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    df = df[(df.Size_sqft.between(150,10000)) & (df.BHK.between(1,10)) & (df.Price.between(100000,1000000000))]
    df["BHK"] = df["BHK"].astype(int)
    df["Property_Age"] = df["Property_Age"].clip(0,100)
    df["Parking"] = df["Parking"].clip(0,10)
    for col in ["City","Property_Type","Furnishing_Status"]:
        df[col] = df[col].astype(str).str.strip()
    return df.reset_index(drop=True)
