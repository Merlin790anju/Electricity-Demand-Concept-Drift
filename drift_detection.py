
import pandas as pd
from river.drift import ADWIN

# Load baseline predictions
data = pd.read_csv("dataset/baseline_predictions.csv")

# Calculate absolute prediction errors
data["Absolute_Error"] = abs(
    data["Actual_Demand"] - data["Predicted_Demand"]
)

# Initialize ADWIN detector
detector = ADWIN(delta=0.002)

# Store drift detection results
drift_points = []

# Monitor prediction errors
for i, error in enumerate(data["Absolute_Error"]):

    detector.update(error)

    if detector.drift_detected:
        drift_points.append(i)

# Display results
print("ADWIN DRIFT DETECTION RESULTS")
print("-----------------------------")

print("Total observations:", len(data))
print("Total drift points detected:", len(drift_points))

print("Drift locations:", drift_points)

# Save results
data["Drift_Detected"] = False
data.loc[drift_points, "Drift_Detected"] = True

data.to_csv("dataset/adwin_results.csv", index=False)

print("\nADWIN results saved successfully!")
