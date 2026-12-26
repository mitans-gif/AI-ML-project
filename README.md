# GharMitra — Indian House Price Prediction

An academic regression project with a Streamlit web app and an Extra Trees machine-learning model.

## Dataset: read this before using

Source repository: https://github.com/riyasingla121/house-price-prediction-eda  
CSV file: https://github.com/riyasingla121/house-price-prediction-eda/blob/main/Indian_House_Price_Dataset.csv

The source describes 5,000 property records from Bengaluru, Hyderabad, Chandigarh, Delhi, Pune and Mumbai. It does **not** include Ahmedabad. The app permits Ahmedabad as an experimental selection, but its output is a pooled cross-city estimate based on property attributes, not an Ahmedabad-calibrated valuation. The dataset description does not prove every row is a verified completed sale. Do not present it as official transaction data.

## Features

- Streamlit interface
- Automatic dataset download and data cleaning
- Extra Trees regression pipeline
- Train/test split (80/20)
- MAE, RMSE and R² evaluation
- Saved model using Joblib
- Ahmedabad limitation warning

## Project structure

```text
house_price_prediction/
├── app.py
├── data_loader.py
├── train_model.py
├── requirements.txt
├── README.md
├── Project_Report.pdf
├── data/
│   └── README.txt
└── models/
    └── (model and metrics generated after training)
```

## Run on Windows

1. Install Python 3.10 or newer.
2. Open this folder in VS Code and open Terminal.
3. Create a virtual environment:

   ```bash
   python -m venv venv
   ```

4. Activate it:

   ```bash
   venv\Scripts\activate
   ```

5. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

6. Train the model (first run downloads the CSV):

   ```bash
   python train_model.py
   ```

7. Launch the web app:

   ```bash
   streamlit run app.py
   ```

Open the local URL printed in Terminal, usually http://localhost:8501.

## macOS/Linux

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

## Model methodology

- Target: `Price` in INR
- Categorical: property type, furnishing status
- Numeric: BHK, area, age, parking, facility distances, location rating, amenities score
- Algorithm: ExtraTreesRegressor (350 trees)
- Split: 80% train / 20% test, random state 42
- Metrics: MAE, RMSE, R²

City and locality are excluded because the source has no Ahmedabad observations. This is a pooled cross-city educational model, not a locality-aware valuation model.

## Troubleshooting

- Dataset download fails: download the CSV from the source page and save as `data/Indian_House_Price_Dataset.csv`.
- `streamlit` not recognized: activate the venv and run `python -m streamlit run app.py`.
- Missing package: run `pip install -r requirements.txt`.
- Model missing: run `python train_model.py`.

## Academic integrity

Cite the source dataset. Do not claim that you collected it yourself. State clearly that Ahmedabad is not included and explain the model's limitations.
