import streamlit as st
import pandas as pd
import joblib


model    = joblib.load('model/car_price_model.pkl')
encoders = joblib.load('model/encoders.pkl')


st.set_page_config(
    page_title=" Car Price Predictor",
    page_icon="🚗",
    layout="centered"
)

st.title(" Used Car Price Predictor")
st.markdown("Enter the details of the car to get an estimated selling price.")
st.divider()


col1, col2 = st.columns(2)

with col1:
    year         = st.number_input("Manufacturing Year", 2000, 2024, 2018)
    kms_driven   = st.number_input("KMs Driven", 500, 500000, 40000, step=1000)
    present_price = st.number_input("Present Showroom Price (in Lakhs)", 1.0, 100.0, 6.0)
    fuel_type    = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])

with col2:
    seller_type  = st.selectbox("Seller Type", ["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
    owner        = st.selectbox("Number of Previous Owners", [0, 1, 2, 3])

st.divider()


if st.button("💰 Predict Price", use_container_width=True, type="primary"):

    Car_Age = 2024 - year

    input_df = pd.DataFrame([{
        'Present_Price' : present_price,
        'Kms_Driven'    : kms_driven,
        'Fuel_Type'     : fuel_type,
        'Seller_Type'   : seller_type,
        'Transmission'  : transmission,
        'Owner'         : owner,
        'Car_Age'       : Car_Age,
    }])

    
    for col in ['Fuel_Type', 'Seller_Type', 'Transmission']:
        input_df[col] = encoders[col].transform(input_df[col])

    predicted_price = model.predict(input_df)[0]

    st.success(f"### 🏷️ Estimated Price: ₹ {predicted_price:.2f} Lakhs")

    low  = predicted_price * 0.90
    high = predicted_price * 1.10
    st.info(f"📊 Likely range: ₹ {low:.2f}L — ₹ {high:.2f}L")

st.markdown("---")

