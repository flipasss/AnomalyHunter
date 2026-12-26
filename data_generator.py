import numpy as np
import pandas as pd

def generate_data():
    np.random.seed(42)
    temperatures = np.random.normal(loc=35, scale=5, size=2000)
    anomalies = np.random.normal(loc=80, scale=5, size=100)

    data = np.concatenate([temperatures, anomalies])

    labels = np.concatenate([
        np.zeros(len(temperatures)),
        np.ones(len(anomalies))
    ])

    df = pd.DataFrame({
        "temperature": data,
        "actual_anomaly": labels.astype(int)
    })

    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    return df