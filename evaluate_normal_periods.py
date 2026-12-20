
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = pd.read_csv("dataset/combined_model_predictions.csv")

adwin = pd.read_csv("dataset/adwin_results.csv")
ph = pd.read_csv("dataset/page_hinkley_normalized_results.csv")

data["ADWIN_Drift"] = adwin["Drift_Detected"]
data["PageHinkley_Drift"] = ph["Drift_Detected"]

# Observations not flagged by either detector
normal = data[
    (~data["ADWIN_Drift"]) &
    (~data["PageHinkley_Drift"])
]

models = {
    "Baseline RF": "Baseline_RF",
    "Incremental SGD": "Incremental_SGD",
    "Rolling Window RF": "Rolling_Window_RF"
}

print("NORMAL PERIOD PERFORMANCE")
print("--------------------------")
print("Observations:", len(normal))

for name, column in models.items():

    mae = mean_absolute_error(
        normal["Actual_Demand"],
        normal[column]
    )

    rmse = np.sqrt(
        mean_squared_error(
            normal["Actual_Demand"],
            normal[column]
        )
    )

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
