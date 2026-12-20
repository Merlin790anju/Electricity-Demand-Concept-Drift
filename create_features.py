
import pandas as pd

# Load cleaned dataset
data = pd.read_csv("dataset/processed_electricity.csv")

# Convert timestamp
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Sort by time
data = data.sort_values("Timestamp")

# Create historical demand features
data["Lag_1"] = data["Total_Demand"].shift(1)
data["Lag_2"] = data["Total_Demand"].shift(2)
data["Lag_4"] = data["Total_Demand"].shift(4)

# Predict demand for the next 15 minutes
data["Target"] = data["Total_Demand"].shift(-1)

# Remove rows with missing values
data = data.dropna()

# Save feature dataset
data.to_csv("dataset/forecasting_features.csv", index=False)

print("Feature creation completed!")
print("Dataset shape:", data.shape)
print(data.head())
