from fastapi import FastAPI, HTTPException
from pydantic import BaseModel 
from pathlib import Path
import pandas as pd
import joblib

model_path='models/best_model.joblib'
model=joblib.load(model_path)

app=FastAPI(title='metro interstate traffic',
            description=' predict traffic volume using weather and temporal features .', version='1.0.0')


class traficInput(BaseModel):
    temp: float
    rain_1h: float
    snow_1h: float        # new
    clouds_all: float
    hour: int
    day: int
    month: int            # new
    is_weekend: int
    holiday: str
    weather_main: str
    weather_description: str
@app.get('/')

def home():
    return {
        'message': 'metro interstate'
    }
@app.post('/predict')

def predict_traffic(data:traficInput):
    input_data = pd.DataFrame([data.model_dump()])
    prediction=model.predict(input_data)
    return {
        'predicted traffic volume':float(prediction[0])
    }