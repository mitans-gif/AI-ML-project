from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
from data_loader import load_dataset
from train_model import train, MODEL_PATH, METRICS_PATH, FEATURES

st.set_page_config(page_title="GharMitra | House Price Predictor",page_icon="🏠",layout="wide")
st.markdown("""
<style>
.main{background:#f7f8fc}
.hero{padding:1.35rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#102a43,#256d85);color:white;margin-bottom:1.2rem}
.hero h1{color:white;margin:0 0 .25rem}.hero p{color:#e7f4f8;margin:0}
div[data-testid="stForm"]{background:white;padding:1.2rem;border-radius:16px;border:1px solid #e6eaf0}
</style>
""",unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🏠 GharMitra — House Price Predictor</h1><p>Machine-learning estimate using a multi-city Indian housing dataset.</p></div>',unsafe_allow_html=True)

@st.cache_data
def get_data():
    return load_dataset()

@st.cache_resource
def get_model():
    if not MODEL_PATH.exists() or not METRICS_PATH.exists():
        return train()
    return joblib.load(MODEL_PATH),json.loads(METRICS_PATH.read_text(encoding="utf-8"))

try:
    data=get_data()
    model,metrics=get_model()
except Exception as exc:
    st.error(str(exc))
    st.info("If automatic download fails, place the source CSV in the data folder, then run: python train_model.py")
    st.stop()

st.subheader("Enter property details")
city_choices=["Ahmedabad (experimental cross-city estimate)"]+sorted(data.City.unique().tolist())
with st.form("predict"):
    a,b,c=st.columns(3)
    with a:
        city=st.selectbox("City",city_choices)
        prop_type=st.selectbox("Property type",sorted(data.Property_Type.unique()))
        area=st.number_input("Built-up area (sq. ft.)",150,10000,1200,50)
        bhk=st.selectbox("Bedrooms (BHK)",[1,2,3,4,5,6],index=1)
    with b:
        age=st.slider("Property age (years)",0,60,5)
        furnishing=st.selectbox("Furnishing status",sorted(data.Furnishing_Status.unique()))
        parking=st.selectbox("Parking spaces",list(range(6)),index=1)
        rating=st.slider("Location rating (1–10)",1,10,7)
    with c:
        metro=st.number_input("Distance to metro (km)",0.0,50.0,3.0,0.5)
        school=st.number_input("Distance to school (km)",0.0,50.0,2.0,0.5)
        hospital=st.number_input("Distance to hospital (km)",0.0,50.0,2.5,0.5)
        amenities=st.slider("Amenities score (1–10)",1,10,6)
    submitted=st.form_submit_button("Predict estimated price",type="primary",use_container_width=True)

if submitted:
    row=pd.DataFrame([{
        "Property_Type":prop_type,"BHK":int(bhk),"Size_sqft":float(area),
        "Property_Age":int(age),"Furnishing_Status":furnishing,"Parking":int(parking),
        "Metro_Distance_km":float(metro),"School_Distance_km":float(school),
        "Hospital_Distance_km":float(hospital),"Location_Rating":int(rating),
        "Amenities_Score":int(amenities)
    }])
    price=max(0,float(model.predict(row[FEATURES])[0]))
    st.success("Prediction generated")
    st.metric("Estimated property price",f"₹{price:,.0f}")
    st.caption(f"Approx. ₹{price/area:,.0f} per sq. ft. | Area: {area:,.0f} sq. ft.")
    if city.startswith("Ahmedabad"):
        st.warning("Ahmedabad is not in the training data. This is a pooled cross-city estimate, not an Ahmedabad-specific valuation.")
    else:
        st.info("City is displayed for context only. City and locality are not model inputs; this is a pooled cross-city estimate.")

st.divider()
st.subheader("Model and dataset overview")
x1,x2,x3,x4=st.columns(4)
x1.metric("Clean records",f"{metrics['rows_after_cleaning']:,}")
x2.metric("Cities in dataset",len(metrics["cities"]))
x3.metric("Test MAE",f"₹{metrics['mae_inr']:,.0f}")
x4.metric("R² score",f"{metrics['r2']:.3f}")
with st.expander("Dataset cities and evaluation"):
    st.write("Cities:",", ".join(metrics["cities"]))
    st.write(f"Training rows: {metrics['train_rows']:,} | Test rows: {metrics['test_rows']:,}")
    st.write(f"RMSE: ₹{metrics['rmse_inr']:,.0f}")
    st.write("Features:",", ".join(metrics["features"]))
with st.expander("Important limitations"):
    st.markdown("""
    - Source data has 5,000 rows across Bengaluru, Hyderabad, Chandigarh, Delhi, Pune and Mumbai.
    - Ahmedabad is not represented; Ahmedabad predictions are experimental pooled estimates.
    - City/locality are excluded from model features.
    - The source documentation does not establish every row as a verified completed sale.
    - Educational use only; not a professional valuation or investment recommendation.
    """)
st.caption("Academic ML project • Python • Pandas • scikit-learn • Streamlit")
