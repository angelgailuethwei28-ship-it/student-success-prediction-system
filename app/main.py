from pathlib import Path
from typing import Literal
import json

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "student_success_model.joblib"
METRICS_PATH = BASE_DIR / "reports" / "model_metrics.json"
DASHBOARD_PATH = BASE_DIR / "reports" / "monitoring_dashboard.html"

FEATURES = [
    "G1",
    "studytime",
    "failures",
    "absences",
    "internet",
    "famsup",
    "schoolsup",
    "paid",
    "higher",
    "health",
]

app = FastAPI(
    title="Student Success Prediction System",
    description="Predicts whether a student may need early academic support.",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

prediction_counts = {
    "total_predictions": 0,
    "need_support_predictions": 0,
    "success_predictions": 0,
    "success_probability_total": 0.0,
}


class StudentInput(BaseModel):
    G1: float = Field(..., ge=0, le=20, description="First-period grade, 0 to 20")
    studytime: int = Field(..., ge=1, le=4, description="Weekly study time level, 1 to 4")
    failures: int = Field(..., ge=0, le=4, description="Number of past class failures")
    absences: int = Field(..., ge=0, le=93, description="Number of school absences")
    internet: Literal["yes", "no"]
    famsup: Literal["yes", "no"]
    schoolsup: Literal["yes", "no"]
    paid: Literal["yes", "no"]
    higher: Literal["yes", "no"]
    health: int = Field(..., ge=1, le=5, description="Health status, 1 to 5")

    model_config = {
        "json_schema_extra": {
            "example": {
                "G1": 6,
                "studytime": 1,
                "failures": 1,
                "absences": 12,
                "internet": "no",
                "famsup": "no",
                "schoolsup": "no",
                "paid": "no",
                "higher": "yes",
                "health": 3,
            }
        }
    }


@app.get("/")
def root():
    return {
        "system": "Student Success Prediction System",
        "message": "Use /docs to test the API, /health to check the service, and /predict to make a prediction.",
        "version": "1.0.0",
    }


@app.get("/health")
def health():
    return {
        "status": "ok" if model is not None else "model_not_loaded",
        "model_loaded": model is not None,
        "model_path": str(MODEL_PATH),
    }


@app.get("/model-info")
def model_info():
    if not METRICS_PATH.exists():
        return {"message": "Model metrics file not found."}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@app.get("/dashboard")
def dashboard():
    if not DASHBOARD_PATH.exists():
        return {"message": "Monitoring dashboard not found."}
    return FileResponse(DASHBOARD_PATH, media_type="text/html")

@app.get("/metrics")
def metrics():
    total = prediction_counts["total_predictions"]
    average_success_probability = (
        prediction_counts["success_probability_total"] / total if total else 0.0
    )
    return {
        "total_predictions": total,
        "need_support_predictions": prediction_counts["need_support_predictions"],
        "success_predictions": prediction_counts["success_predictions"],
        "average_success_probability": round(average_success_probability, 4),
    }


@app.post("/predict")
def predict(student: StudentInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    input_data = pd.DataFrame([student.model_dump()], columns=FEATURES)
    probabilities = model.predict_proba(input_data)[0]
    classes = list(model.classes_)
    success_probability = float(probabilities[classes.index(1)])
    need_support_probability = float(probabilities[classes.index(0)])
    prediction = int(success_probability >= 0.50)

    if success_probability < 0.40:
        risk_level = "high"
        recommendation = "Offer early academic support and check in with the student."
    elif success_probability < 0.65:
        risk_level = "medium"
        recommendation = "Monitor progress and offer study support."
    else:
        risk_level = "low"
        recommendation = "Continue normal support and encouragement."

    prediction_counts["total_predictions"] += 1
    prediction_counts["success_probability_total"] += success_probability
    if prediction == 1:
        prediction_counts["success_predictions"] += 1
    else:
        prediction_counts["need_support_predictions"] += 1

    return {
        "prediction": prediction,
        "prediction_label": "success" if prediction == 1 else "may_need_support",
        "success_probability": round(success_probability, 4),
        "need_support_probability": round(need_support_probability, 4),
        "risk_level": risk_level,
        "recommendation": recommendation,
        "human_decision_required": True,
        "model": "logistic_regression",
        "model_version": "1.0.0",
    }
