import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from data_generator import generate_data
from model_optimizer import optimize_model

df = generate_data()

# Split data into training and testing
train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["actual_anomaly"]
)

# Split training data into training and validation
train_df, validation_df = train_test_split(
    train_df,
    test_size=0.25,
    random_state=42,
    stratify=train_df["actual_anomaly"]
)

# Model optimization
model = optimize_model(train_df, validation_df)

# Test the best model
df = test_df.copy()

df["prediction"] = model.predict(df[["temperature"]])

anomalies = df[df["prediction"] == -1]
normal = df[df["prediction"] == 1]

print("\nDetected anomalies:")
print(anomalies)

print("Total data points:", len(df))
print("Detected anomalies:", len(anomalies))

# Model evaluation
y_true = df["actual_anomaly"]
y_pred = (df["prediction"] == -1).astype(int)

precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print("\nModel Evaluation:")
print(f"Precision: {precision:.2%}")
print(f"Recall: {recall:.2%}")
print(f"F1-Score: {f1:.2%}")

# Visualization
plt.figure(figsize=(12, 6))

plt.scatter(normal.index, normal["temperature"],
            color="green", label="Normal")

plt.scatter(anomalies.index, anomalies["temperature"],
            color="red", label="Anomaly")

plt.title("Anomaly Hunter - Temperature Analysis")
plt.xlabel("Data point")
plt.ylabel("Temperature (°C)")

plt.legend()
plt.grid(alpha=0.2)
plt.show()