from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/student-mat.csv")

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

YES_NO_FEATURES = ["internet", "famsup", "schoolsup", "paid", "higher"]
NUMERIC_FEATURES = ["G1", "studytime", "failures", "absences", "health", "G3"]

df = pd.read_csv(DATA_PATH, sep=";")
df["student_success"] = (df["G3"] >= 10).astype(int)

print("Dataset file:", DATA_PATH)
print("Rows:", len(df))
print("Columns:", len(df.columns))
print()
print("Column names:")
print(list(df.columns))
print()
print("Total missing values:", int(df.isna().sum().sum()))
print()
print("Selected model features present:", all(col in df.columns for col in FEATURES))
print("Selected features:", FEATURES)
print()
print("Target counts (1 = success, 0 = may need support):")
print(df["student_success"].value_counts().sort_index())
print()
print("Success rate:", round(df["student_success"].mean() * 100, 2), "%")
print()
print("First 5 selected rows:")
print(df[FEATURES + ["G3", "student_success"]].head())
print()
print("Numeric summary:")
print(df[NUMERIC_FEATURES].describe().round(2))
print()
for col in YES_NO_FEATURES:
    print(col, "counts:")
    print(df[col].value_counts(dropna=False))
    print()
