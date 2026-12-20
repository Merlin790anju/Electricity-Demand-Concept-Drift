
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load actual and predicted values
results = pd.read_csv("dataset/adwin_adaptive_predictions.csv")

# Load ADWIN detection locations
detections = pd.read_csv("dataset/adwin_adaptive_detections.csv")

# Mark detected observations
results["Drift"] = 0

drift_indices = detections["Drift_Index"].astype(int).tolist()

results.loc[drift_indices, "Drift"] = 1

# Evaluation function
def evaluate(data, label):

    if len(data) == 0:
        print(f"\n{label}: No observations")
        return

    mae = mean_absolute_error(
        data["Actual_Demand"],
        data["Predicted_Demand"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            data["Actual_Demand"],
            data["Predicted_Demand"]
        )
    )

    print(f"\n{label}")
    print("-" * 35)
    print("Observations:", len(data))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))


# Separate observations
drift_data = results[results["Drift"] == 1]
normal_data = results[results["Drift"] == 0]

print("ADWIN-TRIGGERED MODEL PERFORMANCE")
print("=" * 45)

evaluate(results, "OVERALL PERFORMANCE")
evaluate(drift_data, "DETECTED-CHANGE OBSERVATIONS")
evaluate(normal_data, "NON-DETECTED OBSERVATIONS")

print("\nEvaluation completed successfully!")
