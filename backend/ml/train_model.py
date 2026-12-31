


import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ----------------------------------
# 1. Load dataset
# ----------------------------------

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "fake_job_postings.csv"
)

df = pd.read_csv(DATA_PATH)

print("Dataset loaded:", df.shape)

# ----------------------------------
# 2. Select text features
# ----------------------------------

TEXT_COLUMNS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits"
]

TARGET_COLUMN = "fraudulent"

required_columns = TEXT_COLUMNS + [TARGET_COLUMN]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df[TEXT_COLUMNS] = (
    df[TEXT_COLUMNS]
    .fillna("")
    .astype(str)
)

X = df[TEXT_COLUMNS].agg(" ".join, axis=1)
y = df[TARGET_COLUMN].astype(int)

# ----------------------------------
# 3. Split dataset
# ----------------------------------

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining records:", len(X_train))
print("Validation records:", len(X_val))
print("Testing records:", len(X_test))

# ----------------------------------
# 4. Create ML pipeline
# ----------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=2,
            max_features=50000
        )
    ),
    (
        "classifier",
        MultinomialNB(alpha=0.5)
    )
])

# ----------------------------------
# 5. Train model
# ----------------------------------

print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

# ----------------------------------
# 6. Threshold experiments
# ----------------------------------

val_probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [0.50, 0.40, 0.30, 0.20, 0.10]

print("\n========== VALIDATION THRESHOLD EXPERIMENT ==========")

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    print(f"\nThreshold: {threshold}")

    print(
        classification_report(
            y_val,
            val_predictions,
            labels=[0, 1],
            target_names=["Genuine", "Fraudulent"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_val,
            val_predictions,
            labels=[0, 1]
        )
    )

# ----------------------------------
# 7. Final test evaluation
# ----------------------------------

FINAL_THRESHOLD = 0.20

test_probabilities = model.predict_proba(X_test)[:, 1]

y_pred = (
    test_probabilities >= FINAL_THRESHOLD
).astype(int)

print("\n========== FINAL TEST EVALUATION ==========")

print("Selected threshold:", FINAL_THRESHOLD)

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, y_pred), 4)
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Genuine", "Fraudulent"],
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )
)

# ----------------------------------
# 8. Inspect missed fraudulent jobs
# ----------------------------------

results = pd.DataFrame({
    "actual": y_test,
    "predicted": y_pred,
    "job_text": X_test
})

missed_frauds = results[
    (results["actual"] == 1) &
    (results["predicted"] == 0)
]

print("\n========== MISSED FRAUDULENT JOBS ==========")

print("Number of missed frauds:", len(missed_frauds))

for index, row in missed_frauds.head(5).iterrows():

    print("\n------------------------------")
    print("Job text:")
    print(row["job_text"][:1000])
# ----------------------------------
# SAVE FINAL MODEL
# ----------------------------------

import joblib
from pathlib import Path

model_path = Path(__file__).resolve().parent.parent / "models" / "fake_job_detector.joblib"

joblib.dump(
    {
        "model": model,
        "threshold": 0.20
    },
    model_path
)

print("\nFinal model saved successfully!")
print("Location:", model_path)