import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "models" / "student_success_model.joblib"
JSON_PATH = BASE_DIR / "reports" / "drift_report.json"
MD_PATH = BASE_DIR / "reports" / "drift_report.md"

FEATURES = [
    "G1", "studytime", "failures", "absences", "internet",
    "famsup", "schoolsup", "paid", "higher", "health",
]
NUMERIC = ["G1", "studytime", "failures", "absences", "health"]
CATEGORICAL = ["internet", "famsup", "schoolsup", "paid", "higher"]


def psi_from_proportions(reference, current):
    reference = np.clip(np.asarray(reference, dtype=float), 0.0001, None)
    current = np.clip(np.asarray(current, dtype=float), 0.0001, None)
    reference = reference / reference.sum()
    current = current / current.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))


def numeric_psi(reference, current):
    quantiles = np.unique(np.quantile(reference, [0, 0.25, 0.5, 0.75, 1.0]))
    if len(quantiles) < 3:
        values = sorted(set(reference) | set(current))
        ref_props = [(reference == value).mean() for value in values]
        cur_props = [(current == value).mean() for value in values]
        return psi_from_proportions(ref_props, cur_props)
    edges = quantiles.copy()
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    return psi_from_proportions(ref_counts / len(reference), cur_counts / len(current))


def categorical_psi(reference, current):
    values = sorted(set(reference) | set(current))
    ref_props = [(reference == value).mean() for value in values]
    cur_props = [(current == value).mean() for value in values]
    return psi_from_proportions(ref_props, cur_props)


def status(psi):
    if psi < 0.10:
        return "stable"
    if psi <= 0.25:
        return "watch"
    return "drift_alert"


def prediction_summary(model, frame):
    probabilities = model.predict_proba(frame[FEATURES])
    success_index = list(model.classes_).index(1)
    success_probability = probabilities[:, success_index]
    return {
        "average_success_probability": round(float(success_probability.mean()), 4),
        "need_support_rate": round(float((success_probability < 0.5).mean()), 4),
        "high_risk_rate": round(float((success_probability < 0.4).mean()), 4),
    }


def compare(model, reference, current, label):
    rows = []
    for feature in FEATURES:
        if feature in NUMERIC:
            psi = numeric_psi(reference[feature], current[feature])
            reference_value = round(float(reference[feature].mean()), 4)
            current_value = round(float(current[feature].mean()), 4)
            value_type = "mean"
        else:
            psi = categorical_psi(reference[feature], current[feature])
            reference_value = round(float((reference[feature] == "yes").mean()), 4)
            current_value = round(float((current[feature] == "yes").mean()), 4)
            value_type = "yes_rate"
        rows.append({
            "feature": feature,
            "value_type": value_type,
            "reference": reference_value,
            "current": current_value,
            "psi": round(float(psi), 4),
            "status": status(psi),
        })

    max_psi = max(row["psi"] for row in rows)
    return {
        "label": label,
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "missing_values_current": int(current[FEATURES].isna().sum().sum()),
        "max_psi": round(float(max_psi), 4),
        "overall_status": status(max_psi),
        "alert_features": [row["feature"] for row in rows if row["status"] == "drift_alert"],
        "watch_features": [row["feature"] for row in rows if row["status"] == "watch"],
        "reference_predictions": prediction_summary(model, reference),
        "current_predictions": prediction_summary(model, current),
        "features": rows,
    }


def main():
    data = pd.read_csv(DATA_PATH, sep=";")
    data["student_success"] = (data["G3"] >= 10).astype(int)
    reference, current = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["student_success"],
    )

    simulated = current.copy()
    simulated["absences"] = (simulated["absences"] * 2 + 5).clip(upper=93)
    positions = np.arange(len(simulated))
    simulated.loc[positions % 2 == 0, "studytime"] = (
        simulated.loc[positions % 2 == 0, "studytime"] - 1
    ).clip(lower=1)
    simulated.loc[positions % 3 == 0, "internet"] = "no"

    model = joblib.load(MODEL_PATH)
    report = {
        "system": "Student Success Prediction System",
        "method": "Population Stability Index (PSI) by input feature",
        "thresholds": {
            "stable": "PSI < 0.10",
            "watch": "0.10 <= PSI <= 0.25",
            "drift_alert": "PSI > 0.25",
        },
        "reference": "Training split, 316 rows",
        "comparisons": [
            compare(model, reference, current, "Held-out test data"),
            compare(model, reference, simulated, "Simulated drift scenario (not real students)"),
        ],
        "monitoring_actions": [
            "Check /health and /metrics regularly.",
            "Review input distributions and prediction rates for each new student cohort.",
            "Investigate any feature with PSI above 0.25 before trusting predictions.",
            "Collect approved local outcome data and retrain only after validation and fairness review.",
            "Keep a human decision-maker in the loop; predictions offer support, never punishment.",
        ],
    }

    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Monitoring and Drift Report",
        "",
        "System: Student Success Prediction System",
        "",
        "Method: Population Stability Index (PSI) for each model input.",
        "PSI below 0.10 is stable, 0.10 to 0.25 is watch, and above 0.25 is a drift alert.",
        "",
    ]
    for comparison in report["comparisons"]:
        lines.extend([
            "## " + comparison["label"],
            "",
            "Reference rows: " + str(comparison["reference_rows"]),
            "Current rows: " + str(comparison["current_rows"]),
            "Missing values in current inputs: " + str(comparison["missing_values_current"]),
            "Maximum PSI: " + str(comparison["max_psi"]),
            "Overall status: " + comparison["overall_status"],
            "Alert features: " + (", ".join(comparison["alert_features"]) or "none"),
            "Watch features: " + (", ".join(comparison["watch_features"]) or "none"),
            "",
            "| Feature | Reference | Current | PSI | Status |",
            "| --- | ---: | ---: | ---: | --- |",
        ])
        for row in comparison["features"]:
            lines.append(
                "| " + row["feature"] + " | " + str(row["reference"]) + " | "
                + str(row["current"]) + " | " + str(row["psi"]) + " | " + row["status"] + " |"
            )
        lines.extend([
            "",
            "Reference predictions: " + json.dumps(comparison["reference_predictions"]),
            "Current predictions: " + json.dumps(comparison["current_predictions"]),
            "",
        ])

    lines.extend(["## Monitoring actions", ""])
    lines.extend("- " + action for action in report["monitoring_actions"])
    lines.append("")
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")

    print("Drift report created:")
    print(JSON_PATH)
    print(MD_PATH)
    for comparison in report["comparisons"]:
        print(
            comparison["label"] + ": status=" + comparison["overall_status"]
            + ", max_psi=" + str(comparison["max_psi"])
            + ", alerts=" + (", ".join(comparison["alert_features"]) or "none")
            + ", watch=" + (", ".join(comparison["watch_features"]) or "none")
        )
        print("  current predictions:", comparison["current_predictions"])


if __name__ == "__main__":
    main()
