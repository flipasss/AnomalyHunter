from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score


def optimize_model(train_df, validation_df):

    contamination_values = [0.03, 0.05, 0.07, 0.1]
    estimator_values = [100, 200, 300]

    best_model = None
    best_score = -1

    for contamination in contamination_values:
        for n_estimators in estimator_values:

            model = IsolationForest(
                contamination=contamination,
                n_estimators=n_estimators,
                random_state=42
            )

            model.fit(train_df[["temperature"]])

            predictions = model.predict(
                validation_df[["temperature"]]
            )

            y_pred = (predictions == -1).astype(int)
            y_true = validation_df["actual_anomaly"]

            score = f1_score(y_true, y_pred, zero_division=0)

            print(f"Contamination: {contamination} | "
                  f"Estimators: {n_estimators} | "
                  f"F1-Score: {score:.2%}")

            if score > best_score:
                best_score = score
                best_model = model

    print("\nBest model parameters:")
    print("Contamination:", best_model.contamination)
    print("Estimators:", best_model.n_estimators)
    print(f"Validation F1-Score: {best_score:.2%}")

    return best_model