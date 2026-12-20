
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load forecasting dataset
data = pd.read_csv("dataset/forecasting_features.csv")

# Select input features
X = data[["Lag_1", "Lag_2", "Lag_4"]]

# Select target
y = data["Target"]

# Chronological train-test split
split_index = int(len(data) * 0.8)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# Create and train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))

print("BASELINE MODEL RESULTS")
print("----------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("MAE:", mae)
print("RMSE:", rmse)

# Save actual and predicted values
results = pd.DataFrame({
    "Actual_Demand": y_test.values,
    "Predicted_Demand": predictions
})

results.to_csv("dataset/baseline_predictions.csv", index=False)

print("\nPredictions saved successfully!")