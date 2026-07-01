from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
import pandas as pd
import pickle

app = FastAPI()

# Load model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Serve HTML page
@app.get("/")
def home():
    return FileResponse("index.html")


# Input schema
class WeatherInput(BaseModel):
    Summary: str
    Precip_Type: str
    Humidity: float
    Wind_Speed: float
    Wind_Bearing: float
    Visibility: float
    Pressure: float


# Prediction API
@app.post("/predict")
def predict(data: WeatherInput):

    df = pd.DataFrame({
        "Summary": [data.Summary],
        "Precip Type": [data.Precip_Type],
        "Humidity": [data.Humidity],
        "Wind Speed (km/h)": [data.Wind_Speed],
        "Wind Bearing (degrees)": [data.Wind_Bearing],
        "Visibility (km)": [data.Visibility],
        "Pressure (millibars)": [data.Pressure]
    })

    prediction = model.predict(df)[0]

    return {
        "Predicted Temperature": round(float(prediction), 2)
    }