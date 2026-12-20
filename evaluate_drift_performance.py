
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = pd.read_csv("dataset/combined_model_predictions.csv")

adwin = pd.read_csv("dataset/adwin_results.csv")
ph = pd.read_csv("dataset/page_hinkley_normalized_results.csv")

data["ADWIN_Drift"] = adwin["Drift_Detected"]
data["PageHinkley_Drift"] = ph["Drift_Detected"]

models = {
    "Baseline RF": "Baseline_RF",
    "Incremental SGD": "Incremental_SGD",
    "Rolling Window RF": "Rolling_Window_RF"
}

def evaluate(group, label):
    print("\n", label)
    print("-" * 45)

    print("Observations:", len(group))

    for name, column in models.items():
        mae = mean_absolute_error(
            group["Actual_Demand"],
            group[column]
        )

        rmse = np.sqrt(mean_squared_error(
            group["Actual_Demand"],
            group[column]
        ))

        print(f"{name}: MAE={mae:.2f}, RMSE={rmse:.2f}")


evaluate(
    data[data["ADWIN_Drift"]],
    "ADWIN DETECTED OBSERVATIONS"
)

evaluate(
    data[data["PageHinkley_Drift"]],
    "PAGE-HINKLEY DETECTED OBSERVATIONS"
)
