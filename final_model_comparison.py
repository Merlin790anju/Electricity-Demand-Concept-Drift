
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load combined predictions
data = pd.read_csv("dataset/combined_model_predictions.csv")

# Load ADWIN-triggered predictions
adaptive = pd.read_csv("dataset/adwin_adaptive_predictions.csv")

# Load ADWIN-triggered detection locations
detections = pd.read_csv("dataset/adwin_adaptive_detections.csv")

# Add ADWIN-triggered predictions
data["ADWIN_Triggered_SGD"] = adaptive["Predicted_Demand"]

# Mark detected observations
data["Drift"] = 0

drift_indices = detections["Drift_Index"].astype(int).tolist()
data.loc[drift_indices, "Drift"] = 1

# Model names and prediction columns
models = {
    "Baseline RF": "Baseline_RF",
    "Incremental SGD": "Incremental_SGD",
    "Rolling Window RF": "Rolling_Window_RF",
    "ADWIN-Triggered SGD": "ADWIN_Triggered_SGD"
}

# Define evaluation groups
groups = {
    "Overall": data,
    "Detected-Change": data[data["Drift"] == 1],
    "Normal": data[data["Drift"] == 0]
}

comparison = []

# Evaluate each model in each group
for group_name, group_data in groups.items():

    for model_name, prediction_column in models.items():

        actual = group_data["Actual_Demand"]
        predicted = group_data[prediction_column]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        comparison.append({
            "Period": group_name,
            "Model": model_name,
            "Observations": len(group_data),
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2)
        })

# Create comparison table
comparison_df = pd.DataFrame(comparison)

print("\nFINAL MODEL COMPARISON")
print("=" * 75)

print(comparison_df.to_string(index=False))

# Save results
comparison_df.to_csv(
    "dataset/final_model_comparison.csv",
    index=False
)

print("\nFinal comparison saved successfully!")
