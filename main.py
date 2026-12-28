from pathlib import Path

import joblib
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from dashboard import plot_results
from data_generator import generate_data
from model_optimizer import optimize_model

MODEL_PATH = Path(__file__).with_name("anomaly_model.joblib")

def evaluate(model, data, title):
    results = data.copy()
    results["prediction"] = model.predict(results[["temperature"]])

    # Isolation Forest uses -1 for anomalies. Our dataset uses 1.
    y_true = results["actual_anomaly"]
    y_pred = (results["prediction"] == -1).astype(int)

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    print(f"\n{title}:")
    print("Total data points:", len(results))
    print("Detected anomalies:", y_pred.sum())
    print(f"Precision: {precision:.2%}")
    print(f"Recall: {recall:.2%}")
    print(f"F1-Score: {f1:.2%}")
    return results, (precision, recall, f1)


def main():
    df = generate_data()

    # Reserve 20% for testing.
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["actual_anomaly"]
    )

    # 25% of the remaining 80% gives us 20% for validation.
    train_df, validation_df = train_test_split(
        train_df, test_size=0.25, random_state=42, stratify=train_df["actual_anomaly"]
    )

    model = optimize_model(train_df, validation_df)
    joblib.dump(model, MODEL_PATH)
    print(f"\nModel saved successfully: {MODEL_PATH.name}")

    results, scores = evaluate(model, test_df, "Model Evaluation")
    print("\nDetected anomalies:")
    print(results[results["prediction"] == -1])

    new_df = generate_data(seed=123)
    evaluate(model, new_df, "Independent Model Evaluation")
    plot_results(results, scores)

if __name__ == "__main__":
    main()