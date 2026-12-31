from pathlib import Path
import json

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/student-mat.csv")
MODEL_PATH = Path("models/student_success_model.joblib")
METRICS_PATH = Path("reports/model_metrics.json")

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

NUMERIC_FEATURES = ["G1", "studytime", "failures", "absences", "health"]
CATEGORICAL_FEATURES = ["internet", "famsup", "schoolsup", "paid", "higher"]


def make_preprocessor(scale_numeric=False):
    numeric_steps = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_steps, NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


df = pd.read_csv(DATA_PATH, sep=";")
df["student_success"] = (df["G3"] >= 10).astype(int)

X = df[FEATURES]
y = df["student_success"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

models = {
    "logistic_regression": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=True)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    ),
    "random_forest": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scale_numeric=False)),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    random_state=42,
                ),
            ),
        ]
    ),
}

results = {}
best_model_name = None
best_model = None
best_score = -1

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))
print()

for model_name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)
    success_index = list(model.classes_).index(1)
    success_probabilities = probabilities[:, success_index]

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, success_probabilities)),
        "need_support_precision": float(report["0"]["precision"]),
        "need_support_recall": float(report["0"]["recall"]),
        "need_support_f1": float(report["0"]["f1-score"]),
        "success_precision": float(report["1"]["precision"]),
        "success_recall": float(report["1"]["recall"]),
        "success_f1": float(report["1"]["f1-score"]),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    results[model_name] = metrics

    print(model_name)
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("ROC-AUC:", round(metrics["roc_auc"], 4))
    print("Need-support precision:", round(metrics["need_support_precision"], 4))
    print("Need-support recall:", round(metrics["need_support_recall"], 4))
    print("Need-support F1:", round(metrics["need_support_f1"], 4))
    print("Confusion matrix:", metrics["confusion_matrix"])
    print()

    if metrics["need_support_f1"] > best_score:
        best_score = metrics["need_support_f1"]
        best_model_name = model_name
        best_model = model

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

metrics_payload = {
    "dataset": str(DATA_PATH),
    "rows": int(len(df)),
    "training_rows": int(len(X_train)),
    "testing_rows": int(len(X_test)),
    "features": FEATURES,
    "target": "student_success = 1 if G3 >= 10, otherwise 0",
    "selection_rule": "Highest F1 score for class 0 (may need support)",
    "selected_model": best_model_name,
    "results": results,
}

METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

print("Selected model:", best_model_name)
print("Saved model:", MODEL_PATH)
print("Saved metrics:", METRICS_PATH)
