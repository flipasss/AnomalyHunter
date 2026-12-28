# Anomaly Hunter

Anomaly Hunter uses an Isolation Forest to flag unusual temperature readings. Train the model on simulated sensor data, explore its mistakes in the dashboard, or enter your own readings in the terminal.

![Dashboard showing 420 test readings, 17 detected anomalies, 6 false alarms and 3 missed anomalies](results/dashboard.png)

## How it works

The generator creates 2,000 readings centered around 35 °C and 100 anomalies centered around 80 °C. Both groups have a standard deviation of 5 °C.

- **Training (60%)** — The model learns from temperature values alone.
- **Validation (20%)** — The program compares 12 combinations of tree count and expected anomaly rate, using the known labels to select the highest F1 score.
- **Testing (20%)** — The dashboard compares the selected model’s predictions with the labels for 420 unseen readings.

The selected model used 300 trees and a contamination setting of 5%.

## Results

| Dataset | Readings | Precision | Recall | F1 score |
| --- | ---: | ---: | ---: | ---: |
| Held-out test set | 420 | 73.91% | 85.00% | 79.07% |
| New synthetic dataset | 2,100 | 73.64% | 81.00% | 77.14% |

The model caught **17 of 20 anomalies** in the test set. It also raised six false alarms. Three of those readings were unusually *low*, even though the generator only injected high-temperature anomalies.

The second dataset uses a different random seed and the same temperature distributions. Performance on real sensor data remains untested.

## Run locally

With Python installed, open PowerShell in the project folder.

### 1. Set up the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Train the model and view the dashboard

```powershell
python main.py
```

This saves the trained model to `anomaly_model.joblib` and exports the dashboard to `results/dashboard.png`. Close the chart window to return to the terminal.

### 3. Try a temperature

```powershell
python predict.py
```

```text
Enter temperature in °C (q to quit): 36,5
Normal temperature

Enter temperature in °C (q to quit): 92.4
Anomaly detected!
```

Use a comma or a decimal point. Enter `q` to quit. The program reuses your saved model across sessions.

## Built with

Python · NumPy · pandas · scikit-learn · Matplotlib · joblib

---

<p align="center">© Andrea Demeter</p>
