import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path(__file__).with_name("anomaly_model.joblib")


def main():
    if not MODEL_PATH.is_file():
        print("Model not found. Run 'python main.py' first.")
        return

    # Only load a model you trained yourself.
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully.")

    while True:
        value = input("\nEnter temperature in °C (q to quit): ").strip()
        if value.lower() == "q":
            break

        try:
            temperature = float(value.replace(",", "."))
            if not math.isfinite(temperature) or abs(temperature) > 3.4e38:
                raise ValueError
        except ValueError:
            print("Please enter a valid number.")
            continue

        data = pd.DataFrame({"temperature": [temperature]})
        prediction = model.predict(data)[0]

        if prediction == -1:
            print("Anomaly detected!")
        else:
            print("Normal temperature")


if __name__ == "__main__":
    main()