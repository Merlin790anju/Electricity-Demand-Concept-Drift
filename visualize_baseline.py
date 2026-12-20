
import pandas as pd
import matplotlib.pyplot as plt

# Load saved predictions
data = pd.read_csv("dataset/baseline_predictions.csv")

# Display first 200 predictions
sample = data.iloc[:200]

# Plot actual vs predicted demand
plt.figure(figsize=(12, 5))

plt.plot(
    sample["Actual_Demand"],
    label="Actual Demand"
)

plt.plot(
    sample["Predicted_Demand"],
    label="Predicted Demand"
)

plt.title("Actual vs Predicted Electricity Demand")
plt.xlabel("Time Steps (15-minute intervals)")
plt.ylabel("Electricity Demand")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
