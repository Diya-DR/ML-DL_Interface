from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


# Test home endpoint
def test_home():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "House Price Prediction API is running!"
    }


# Test valid prediction
def test_prediction():
    payload = {
        "longitude": -122.23,
        "latitude": 37.88,
        "housing_median_age": 41.0,
        "total_rooms": 880.0,
        "total_bedrooms": 129.0,
        "population": 322.0,
        "households": 126.0,
        "median_income": 8.3252,
        "ocean_proximity": "NEAR BAY"
    }

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200
    result = response.json()
    assert "predicted_price" in result
    assert result["predicted_price"] > 0


# Test invalid input
def test_invalid_prediction():
    response = client.post(
        "/predict",
        json={"longitude": -122.23}
    )

    assert response.status_code == 422
