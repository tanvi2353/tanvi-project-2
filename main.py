import os
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "model.joblib")

# Create FastAPI application
app = FastAPI(
    title="Sleep Quality Prediction API",
    description="Machine Learning Sleep Quality Prediction",
    version="1.0.0"
)

# CORS configuration
frontend_origin = os.getenv(
    "FRONTEND_ORIGIN",
    "http://localhost:8080"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        origin.strip()
        for origin in frontend_origin.split(",")
        if origin.strip()
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# Input validation
class SleepData(BaseModel):

    stress_level: float = Field(ge=0, le=10)

    phone_usage_before_sleep_minutes: float = Field(
        ge=0, le=1440
    )

    daily_screen_time_hours: float = Field(
        ge=0, le=24
    )

    sleep_duration_hours: float = Field(
        ge=0, le=24
    )

    notifications_received_per_day: float = Field(ge=0)

    physical_activity_minutes: float = Field(
        ge=0, le=1440
    )

# Health API
@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": True
    }

# Prediction API
@app.post("/predict")
def predict(data: SleepData):

    try:
        input_data = pd.DataFrame([
            data.model_dump()
        ])

        prediction = model.predict(input_data)[0]

        return {
            "predicted_sleep_quality_score": round(
                float(prediction), 2
            ),
            "message": "Prediction successful"
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )