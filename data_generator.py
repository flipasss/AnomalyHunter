import numpy as np
import pandas as pd


def generate_data(seed=42):
    rng = np.random.RandomState(seed)
    temperatures = rng.normal(loc=35, scale=5, size=2000)
    anomalies = rng.normal(loc=80, scale=5, size=100)

    df = pd.DataFrame({
        "temperature": np.concatenate([temperatures, anomalies]),
        "actual_anomaly": np.concatenate([
            np.zeros(len(temperatures), dtype=int),
            np.ones(len(anomalies), dtype=int)
        ])
    })

    return df.sample(frac=1, random_state=seed).reset_index(drop=True)