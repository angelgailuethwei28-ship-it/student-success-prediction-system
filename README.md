# Student Success Prediction System

**Student:** Angel Gai Lueth Wei
**Institution:** Dimmunity Computing Academy
**Course:** AI Model Deployment Capstone

## Live demo

- Live service: https://student-success-prediction-system-33pg.onrender.com
- API documentation: https://student-success-prediction-system-33pg.onrender.com/docs
- Health check: https://student-success-prediction-system-33pg.onrender.com/health
- Monitoring dashboard: https://student-success-prediction-system-33pg.onrender.com/dashboard

The service is deployed on Render from the GitHub main branch using the project Dockerfile. Render auto-deploys new commits to main. The free instance may sleep after inactivity, so open the health check first and wait for it to wake before a demo.

## Purpose

This system predicts whether a student may need early academic support,
so a lecturer can help the student in time. A human always makes the
final decision. The prediction must never be used to punish a student.

## Data

This project uses the public UCI Student Performance dataset,
Mathematics file (`student-mat.csv`), with 395 students.

- Source: UCI Machine Learning Repository
- Authors: Paulo Cortez and Alice Silva
- Licence: Creative Commons Attribution 4.0 (CC BY 4.0)
- Dataset page: https://archive.ics.uci.edu/dataset/320/student+performance

The data came from two Portuguese secondary schools, not from
South Sudan or Dimmunity Computing Academy. The model must be
validated and retrained with local data before any real use.

The raw dataset CSV is not stored in this repository. Download it
from the UCI page above and place it at `data/student-mat.csv`
before running the data-checking or training scripts.

### Model inputs

- `G1` - first-period grade (0 to 20)
- `studytime` - weekly study-time level (1 to 4)
- `failures` - number of past class failures
- `absences` - number of school absences
- `internet` - internet access at home (yes or no)
- `famsup` - family educational support (yes or no)
- `schoolsup` - extra educational support (yes or no)
- `paid` - extra paid classes (yes or no)
- `higher` - wants higher education (yes or no)
- `health` - health status (1 to 5)

### Target

- `student_success` = 1 if the final grade `G3` is 10 or more
- `student_success` = 0 if the final grade `G3` is below 10

`G2` is not used, because it is a later grade and this system is
for early prediction. Sex, school, address, family background,
romantic relationship and alcohol columns are also not used,
for fairness and privacy.

## Model results

Logistic Regression and Random Forest were compared on an 80/20
stratified train/test split (316 training rows, 79 testing rows).

Selected model: **Logistic Regression**

- Accuracy: 0.7975
- ROC-AUC: 0.8908
- Need-support precision: 0.6389
- Need-support recall: 0.8846
- Need-support F1: 0.7419
- Confusion matrix: `[[23, 3], [13, 40]]`

Full metrics are in `reports/model_metrics.json`.
The trained pipeline is saved at `models/student_success_model.joblib`
and is included in this repository so CI and the cloud Docker
build can load the same model.

## API endpoints

- `GET /` - service information
- `GET /health` - health check and model-loaded status
- `GET /model-info` - training metrics and selected model
- `GET /metrics` - prediction counts since the service started
- `POST /predict` - student prediction with probabilities,
  risk level, recommendation and human-decision flag
- `GET /docs` - interactive API documentation

## Run locally

    py -3.13 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python scripts\check_data.py
    python scripts\train_model.py
    python -m pytest -q
    python -m uvicorn app.main:app --reload --port 8000

Then open `http://127.0.0.1:8000/docs`.

## Docker

    docker build -t student-success-prediction-system:1.0.0 .
    docker run -p 8001:8000 student-success-prediction-system:1.0.0

Then open `http://127.0.0.1:8001/docs`.
In the cloud, the container listens on the `PORT` environment
variable provided by the platform.

## CI/CD

GitHub Actions runs on every push to `main` and on pull requests.
It installs the dependencies, runs the automated tests, and builds
the Docker image. See `.github/workflows/ci.yml`.

## Project structure

- `app/` - FastAPI prediction service
- `data/` - local dataset folder, CSV files are not uploaded
- `docs/` - model card and security, privacy and fairness review
- `models/` - saved trained model
- `reports/` - model metrics, monitoring and drift reports
- `scripts/` - data checking, training and drift scripts
- `tests/` - automated tests
- `Dockerfile` - container image definition
- `requirements.txt` - exact library versions

## Responsible use

- Collect only the data the model needs. Do not send student names or IDs.
- A low success probability means "offer support", never "punish".
- Keep a human in the loop and allow the student to respond.
- Document the data source and its limits honestly.

## Status

Local service, automated tests, Docker image definition, GitHub Actions CI and Render cloud deployment are working. Monitoring dashboard and drift report are complete. Model card and final report are in progress.
