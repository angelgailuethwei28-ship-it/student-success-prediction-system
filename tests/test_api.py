from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

NEED_SUPPORT_STUDENT = {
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

SUCCESS_STUDENT = {
    "G1": 16,
    "studytime": 3,
    "failures": 0,
    "absences": 2,
    "internet": "yes",
    "famsup": "yes",
    "schoolsup": "no",
    "paid": "yes",
    "higher": "yes",
    "health": 5,
}


def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["system"] == "Student Success Prediction System"


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True


def test_predict_may_need_support():
    response = client.post("/predict", json=NEED_SUPPORT_STUDENT)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 0
    assert data["prediction_label"] == "may_need_support"
    assert data["risk_level"] == "high"
    assert data["human_decision_required"] is True
    assert round(data["success_probability"] + data["need_support_probability"], 4) == 1.0


def test_predict_success():
    response = client.post("/predict", json=SUCCESS_STUDENT)
    assert response.status_code == 200
    data = response.json()
    assert data["prediction"] == 1
    assert data["prediction_label"] == "success"
    assert data["success_probability"] > 0.65
    assert data["risk_level"] == "low"


def test_predict_validation_error():
    invalid_student = dict(NEED_SUPPORT_STUDENT)
    invalid_student["G1"] = 25
    response = client.post("/predict", json=invalid_student)
    assert response.status_code == 422


def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    data = response.json()
    assert data["selected_model"] == "logistic_regression"
    assert "logistic_regression" in data["results"]
    assert "random_forest" in data["results"]


def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()
    assert "total_predictions" in data
    assert "need_support_predictions" in data
    assert "success_predictions" in data
    assert "average_success_probability" in data


def test_dashboard():
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "Monitoring Dashboard" in response.text
