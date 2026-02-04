import streamlit as st
import pandas as pd
import numpy as np
import pickle

#Page Configr
st.set_page_config(page_title="Energy Prediction Dashboard", layout="wide")

@st.cache_resource
def load_assets():
    model = pickle.load(open('model_rf.pkl', 'rb'))
    scaler_x = pickle.load(open('scaler_X.pkl', 'rb'))
    scaler_y = pickle.load(open('scaler_y.pkl', 'rb'))
    return model, scaler_x, scaler_y

model, scaler_x, scaler_y = load_assets()

st.title("⚡ Energy Consumption Prediction Dashboard")
st.markdown("This tool predicts energy consumption based on user-provided building and environmental parameters.")

st.sidebar.header("Input Parameters")

def user_input_features():
    temp = st.sidebar.slider("Temperature (°C)", 10, 40, 25)
    humidity = st.sidebar.slider("Humidity (%)", 10, 90, 50)
    sqft = st.sidebar.number_input("Square Footage", 500, 5000, 1500)
    occupancy = st.sidebar.slider("Occupancy (People)", 0, 20, 5)
    renewable = st.sidebar.slider("Renewable Energy (kW)", 0, 50, 10)
    
    hvac = st.sidebar.selectbox("HVAC Usage", ["On", "Off"])
    lighting = st.sidebar.selectbox("Lighting Usage", ["On", "Off"])
    day = st.sidebar.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    holiday = st.sidebar.radio("Is it a Holiday?", ["No", "Yes"])

    data = {
    'Temperature': temp,
    'Humidity': humidity,
    'SquareFootage': sqft,
    'Occupancy': occupancy,
    'RenewableEnergy': renewable,

    'HVACUsage_Off': 1 if hvac == "Off" else 0,
    'HVACUsage_On': 1 if hvac == "On" else 0,

    'Holiday_No': 1 if holiday == "No" else 0,
    'Holiday_Yes': 1 if holiday == "Yes" else 0,

    'LightingUsage_Off': 1 if lighting == "Off" else 0,
    'LightingUsage_On': 1 if lighting == "On" else 0,

    'DayOfWeek_Friday': 1 if day == "Friday" else 0,
    'DayOfWeek_Monday': 1 if day == "Monday" else 0,
    'DayOfWeek_Saturday': 1 if day == "Saturday" else 0,
    'DayOfWeek_Sunday': 1 if day == "Sunday" else 0,
    'DayOfWeek_Thursday': 1 if day == "Thursday" else 0,
    'DayOfWeek_Tuesday': 1 if day == "Tuesday" else 0,
    'DayOfWeek_Wednesday': 1 if day == "Wednesday" else 0,
   }
    return pd.DataFrame([data])

input_df = user_input_features()

if st.button("Predict Consumption"):
    try:
        inputs_scaled = scaler_x.transform(input_df)        
        prediction_scaled = model.predict(inputs_scaled)
        prediction = scaler_y.inverse_transform(prediction_scaled.reshape(-1, 1))       
        st.success(f"### Predicted Energy Consumption: {prediction[0][0]:.2f} kWh")
        
        # Meter visual
        st.progress(min(int(prediction[0][0]), 100))
        
    except Exception as e:
        st.error(f"Error in prediction: {e}. Make sure input columns match training features.")

st.info("Note: Energy consumption predictions are derived from a Random Forest Regressor model, achieving an RMSE of 0.1161.")