# Student Success Prediction System

**Student:** Angel Gai Lueth Wei
**Institution:** Dimmunity Computing Academy
**Course:** AI Model Deployment Capstone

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

### Model inputs

- `G1` - first period grade (0 to 20)
- `studytime` - weekly study time level (1 to 4)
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

## How it will work

1. Student data is prepared and documented.
2. A scikit-learn model is trained and evaluated.
3. The model is saved as a versioned pipeline with joblib.
4. A FastAPI service returns a prediction through an API.
5. The service is containerised with Docker and deployed online.
6. Monitoring and drift checks show when the model needs retraining.

## Project structure

- `app/` - FastAPI prediction service
- `data/` - student dataset
- `docs/` - model card and security, privacy and fairness review
- `models/` - saved trained model
- `reports/` - monitoring and drift reports
- `scripts/` - training and drift scripts
- `tests/` - automated tests
- `requirements.txt` - exact library versions
- `.gitignore` - files Git must not upload to GitHub

## Files Git must not upload

The separate `.gitignore` file tells Git not to upload:

- `.venv/` - the virtual environment
- `__pycache__/` and `*.pyc` - Python cache files
- `.pytest_cache/` - test cache files
- `.env` - secret settings and API keys
- `data/*.csv` - student data files
- `models/*.joblib` - saved model files

## Run locally

Activate the virtual environment, install the libraries from
`requirements.txt`, train the model, then start the API with uvicorn.
Full commands will be added as each part is built.

## Responsible use

- Collect only the data the model needs. Do not send student names or IDs.
- A low success probability means "offer support", never "punish".
- Keep a human in the loop and allow the student to respond.
- Document the data source and its limits honestly.

## Status

In progress - built step by step from scratch.
