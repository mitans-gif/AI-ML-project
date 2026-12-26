from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from data_loader import load_dataset

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "house_price_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
FEATURES = ["Property_Type","BHK","Size_sqft","Property_Age","Furnishing_Status","Parking","Metro_Distance_km","School_Distance_km","Hospital_Distance_km","Location_Rating","Amenities_Score"]
CATEGORICAL = ["Property_Type","Furnishing_Status"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]

def train():
    df = load_dataset()
    X, y = df[FEATURES], df["Price"]
    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("num", Pipeline([("imputer",SimpleImputer(strategy="median"))]), NUMERIC)
    ])
    model = Pipeline([("preprocessor",prep),("regressor",ExtraTreesRegressor(n_estimators=350,min_samples_leaf=2,max_features=0.9,random_state=42,n_jobs=-1))])
    X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42)
    model.fit(X_train,y_train)
    pred = model.predict(X_test)
    metrics = {
        "rows_after_cleaning": int(len(df)),
        "cities": sorted(df.City.unique().tolist()),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "mae_inr": round(float(mean_absolute_error(y_test,pred)),2),
        "rmse_inr": round(float(np.sqrt(mean_squared_error(y_test,pred))),2),
        "r2": round(float(r2_score(y_test,pred)),4),
        "model": "ExtraTreesRegressor",
        "features": FEATURES
    }
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model,MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    print("Training complete. Evaluation metrics:")
    print(json.dumps(metrics,indent=2))
    return model,metrics

if __name__ == "__main__":
    train()
