import streamlit as st
import pandas as pd
import pickle
import os
from math import radians, cos, sin, asin, sqrt

# Haversine distance function
def haversine_distance(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1 
    dlat = lat2 - lat1 
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    c = 2 * asin(sqrt(a)) 
    r = 6371 # Radius of earth in kilometers
    return c * r

st.title("Uber Fare Prediction :taxi:")

st.write("""
This app predicts the Uber taxi fare based on the trip details. 
Please enter the details below to get a fare estimate.
""")

# Load the model
@st.cache_resource
def load_model():
    model_path = os.path.join("model", "uber_fare_model.pkl")
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        return model
    else:
        return None

model = load_model()

if model is None:
    st.error("Model not found! Please train the model and save it in 'model/uber_fare_model.pkl'")
else:
    # Inputs
    col1, col2 = st.columns(2)
    
    with col1:
        pickup_latitude = st.number_input("Pickup Latitude", value=40.7128, format="%.6f")
        pickup_longitude = st.number_input("Pickup Longitude", value=-74.0060, format="%.6f")
    
    with col2:
        dropoff_latitude = st.number_input("Dropoff Latitude", value=40.7580, format="%.6f")
        dropoff_longitude = st.number_input("Dropoff Longitude", value=-73.9855, format="%.6f")
        
    st.markdown("---")
    col3, col4 = st.columns(2)
    
    with col3:
        passenger_count = st.slider("Passenger Count", min_value=1, max_value=6, value=1)
        hour = st.slider("Hour of Day (0-23)", min_value=0, max_value=23, value=12)
        
    with col4:
        day = st.slider("Day of Month", min_value=1, max_value=31, value=15)
        month = st.slider("Month", min_value=1, max_value=12, value=6)
        
    if st.button("Predict Fare", type="primary"):
        # Calculate distance
        distance_km = haversine_distance(pickup_longitude, pickup_latitude, dropoff_longitude, dropoff_latitude)
        
        # Prepare input features
        input_data = pd.DataFrame({
            'pickup_latitude': [pickup_latitude],
            'pickup_longitude': [pickup_longitude],
            'dropoff_latitude': [dropoff_latitude],
            'dropoff_longitude': [dropoff_longitude],
            'passenger_count': [passenger_count],
            'hour': [hour],
            'day': [day],
            'month': [month],
            'distance_km': [distance_km]
        })
        
        # Predict
        prediction = model.predict(input_data)[0]
        
        # Display results
        st.success(f"### Predicted Fare Amount: ${prediction:.2f}")
        st.info(f"**Calculated Trip Distance:** {distance_km:.2f} km")
