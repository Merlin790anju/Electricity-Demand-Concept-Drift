
import pandas as pd
from river.drift import PageHinkley

# Load baseline predictions
data = pd.read_csv("dataset/baseline_predictions.csv")

# Calculate absolute prediction errors
data["Absolute_Error"] = (
    data["Actual_Demand"] - data["Predicted_Demand"]
).abs()

# Normalize errors using baseline MAE
baseline_mae = data["Absolute_Error"].mean()

data["Normalized_Error"] = (
    data["Absolute_Error"] / baseline_mae
)

# Initialize Page-Hinkley
detector = PageHinkley(
    min_instances=30,
    delta=0.005,
    threshold=5,
    alpha=0.9999
)

drift_points = []

# Detect changes
for i, error in enumerate(data["Normalized_Error"]):
    detector.update(error)

    if detector.drift_detected:
        drift_points.append(i)

# Display results
print("PAGE-HINKLEY NORMALIZED RESULTS")
print("--------------------------------")
print("Total observations:", len(data))
print("Baseline MAE:", baseline_mae)
print("Total drift points:", len(drift_points))
print("First 20 drift locations:", drift_points[:20])

# Save separately
data["Drift_Detected"] = False
data.loc[drift_points, "Drift_Detected"] = True

data.to_csv(
    "dataset/page_hinkley_normalized_results.csv",
    index=False
)

print("\nNormalized Page-Hinkley results saved!")
