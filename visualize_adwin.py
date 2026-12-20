
import pandas as pd
import matplotlib.pyplot as plt

# Load ADWIN results
data = pd.read_csv("dataset/adwin_results.csv")

# Create time-step index
data["Time_Step"] = range(len(data))

# Get detected drift points
drift_data = data[data["Drift_Detected"] == True]

# Plot prediction errors
plt.figure(figsize=(14, 6))

plt.plot(
    data["Time_Step"],
    data["Absolute_Error"],
    label="Absolute Prediction Error",
    linewidth=0.8
)

# Mark drift points
plt.scatter(
    drift_data["Time_Step"],
    drift_data["Absolute_Error"],
    label="ADWIN Drift Detected",
    marker="x",
    s=50
)

plt.title("ADWIN Concept Drift Detection")
plt.xlabel("Time Steps")
plt.ylabel("Absolute Prediction Error")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()

print("Total drift points:", len(drift_data))
print(drift_data[["Time_Step", "Absolute_Error"]])
print("\nDrift detection summary:")
print("Total drift points:", len(drift_data))

print("\nFirst detected drift points:")
print(drift_data[["Time_Step", "Absolute_Error"]].head(10))

print("\nMaximum prediction error:",
      data["Absolute_Error"].max())

print("Average prediction error:",
      data["Absolute_Error"].mean())