
import pandas as pd

baseline = pd.read_csv("dataset/baseline_predictions.csv")
incremental = pd.read_csv("dataset/incremental_predictions.csv")
rolling = pd.read_csv("dataset/rolling_window_predictions.csv")

comparison = pd.DataFrame({
    "Actual_Demand": baseline["Actual_Demand"],
    "Baseline_RF": baseline["Predicted_Demand"],
    "Incremental_SGD": incremental["Predicted_Demand"],
    "Rolling_Window_RF": rolling["Predicted_Demand"]
})

comparison.to_csv(
    "dataset/combined_model_predictions.csv",
    index=False
)

print("Combined predictions created successfully!")
print("Dataset shape:", comparison.shape)
print("\nFirst five rows:")
print(comparison.head())
