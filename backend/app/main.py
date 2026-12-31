
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load the trained model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "fake_job_detector.joblib"
)

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
THRESHOLD = saved_data["threshold"]

# Create FastAPI application
app = FastAPI(
    title="Fake Job Posting Detector API",
    description="ML-powered job posting risk screening API",
    version="1.0.0"
)

# Allow frontend to communicate with backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class JobRequest(BaseModel):
    job_text: str = Field(
        min_length=10,
        max_length=20000,
        description="Job posting text to analyze"
    )


@app.get("/")
def home():
    return {
        "message": "Fake Job Posting Detector API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True
    }


@app.post("/predict")
def predict_job(request: JobRequest):

    job_text = request.job_text.strip()

    if not job_text:
        raise HTTPException(
            status_code=400,
            detail="Job description cannot be empty"
        )

    try:
        probability = float(
            model.predict_proba([job_text])[0][1]
        )

        prediction = int(probability >= THRESHOLD)

        return {
            "prediction": prediction,
            "result": (
                "Potentially Fraudulent"
                if prediction == 1
                else "Likely Genuine"
            ),
            "fraud_probability": round(probability, 4),
            "threshold": THRESHOLD,
            "disclaimer": (
                "This is an automated screening result, "
                "not a guarantee of job authenticity."
            )
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
