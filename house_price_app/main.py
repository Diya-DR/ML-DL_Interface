import pickle
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

# Initialize FastAPI app
app = FastAPI(title="California House Price Prediction API")

# Load the saved model and scaler
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Define input schema matching your form inputs
class HouseFeatures(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: str  # "<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"

@app.get("/")
def home():
    return {"message": "House Price Prediction API is running!"}

@app.post("/predict")
def predict_price(data: HouseFeatures):
    # One-hot encode ocean_proximity to match drop_first=True column order:
    # ['ocean_proximity_INLAND', 'ocean_proximity_ISLAND', 'ocean_proximity_NEAR BAY', 'ocean_proximity_NEAR OCEAN']
    inland = 1 if data.ocean_proximity == "INLAND" else 0
    island = 1 if data.ocean_proximity == "ISLAND" else 0
    near_bay = 1 if data.ocean_proximity == "NEAR BAY" else 0
    near_ocean = 1 if data.ocean_proximity == "NEAR OCEAN" else 0

    # Arrange features in the EXACT order used during training
    features = np.array([[
        data.longitude,
        data.latitude,
        data.housing_median_age,
        data.total_rooms,
        data.total_bedrooms,
        data.population,
        data.households,
        data.median_income,
        inland,
        island,
        near_bay,
        near_ocean
    ]])

    # Scale features using the saved scaler
    features_scaled = scaler.transform(features)

    # Make prediction
    prediction = model.predict(features_scaled)[0]

    return {
        "predicted_price": round(float(prediction), 2)
    }