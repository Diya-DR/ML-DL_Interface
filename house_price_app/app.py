import streamlit as st
import requests

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="centered")

st.title("🏠 California House Price Predictor")
st.write("Enter the housing details below to predict the median house value.")

# Two-column layout for inputs
col1, col2 = st.columns(2)

with col1:
    longitude = st.number_input("Longitude", value=-122.23, format="%.2f")
    latitude = st.number_input("Latitude", value=37.88, format="%.2f")
    housing_median_age = st.number_input("Housing Median Age", min_value=1.0, max_value=100.0, value=41.0)
    total_rooms = st.number_input("Total Rooms", min_value=1.0, value=880.0)
    total_bedrooms = st.number_input("Total Bedrooms", min_value=1.0, value=129.0)

with col2:
    population = st.number_input("Population", min_value=1.0, value=322.0)
    households = st.number_input("Households", min_value=1.0, value=126.0)
    median_income = st.number_input("Median Income (in $10,000s)", min_value=0.1, value=8.3252, format="%.4f")
    ocean_proximity = st.selectbox(
        "Ocean Proximity",
        ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"],
        index=3
    )

# Predict button
if st.button("Predict House Price", type="primary", use_container_width=True):
    payload = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "ocean_proximity": ocean_proximity
    }

    try:
        response = requests.post("http://127.0.0.1:8000/predict", json=payload)
        if response.status_code == 200:
            result = response.json()
            price = result["predicted_price"]
            st.success(f"### Estimated Median House Value: **${price:,.2f}**")
        else:
            st.error(f"API Error: {response.status_code} - {response.text}")
    except requests.exceptions.ConnectionError:
        st.error("Could not connect to the FastAPI backend. Make sure `uvicorn main:app --reload` is running.")