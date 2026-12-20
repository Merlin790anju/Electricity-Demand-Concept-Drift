
import pandas as pd
import matplotlib.pyplot as plt

# Load final comparison results
data = pd.read_csv("dataset/final_model_comparison.csv")

# Select overall results
overall = data[data["Period"] == "Overall"]

models = overall["Model"]
mae = overall["MAE"]
rmse = overall["RMSE"]

# Create two comparison charts
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# MAE comparison
axes[0].bar(models, mae)
axes[0].set_title("Overall MAE Comparison")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].tick_params(axis="x", rotation=25)

# RMSE comparison
axes[1].bar(models, rmse)
axes[1].set_title("Overall RMSE Comparison")
axes[1].set_ylabel("Root Mean Squared Error")
axes[1].tick_params(axis="x", rotation=25)

plt.suptitle(
    "Electricity Demand Forecasting: Model Comparison",
    fontsize=14
)

plt.tight_layout()

# Save graph
plt.savefig(
    "dataset/final_model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Final comparison graph saved successfully!")
