
import pandas as pd
import numpy as np

from river.drift import ADWIN
from sklearn.linear_model import SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load forecasting data
data = pd.read_csv("dataset/forecasting_features.csv")

features = ["Lag_1", "Lag_2", "Lag_4"]

X = data[features].values
y = data["Target"].values

# Chronological split
split = int(len(data) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Scale features using training data only
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize model and detector
model = SGDRegressor(
    max_iter=1000,
    tol=1e-3,
    random_state=42
)

detector = ADWIN(delta=0.002)

# Initial model training
model.fit(X_train, y_train)

predictions = []
drift_points = []

# Monitor prediction errors
for i in range(len(X_test)):

    x = X_test[i].reshape(1, -1)

    # Predict before updating
    prediction = model.predict(x)[0]

    predictions.append(prediction)

    # Calculate error after actual value becomes available
    error = abs(y_test[i] - prediction)

    detector.update(error)

    # Adapt only when ADWIN detects drift
    if detector.drift_detected:

        drift_points.append(i)

        # Update model using current observation
        model.partial_fit(x, np.array([y_test[i]]))

# Evaluate
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("ADWIN-TRIGGERED ADAPTATION RESULTS")
print("----------------------------------")
print("Test observations:", len(y_test))
print("ADWIN detections:", len(drift_points))
print("Drift locations:", drift_points[:20])
print("MAE:", mae)
print("RMSE:", rmse)

# Save predictions
results = pd.DataFrame({
    "Actual_Demand": y_test,
    "Predicted_Demand": predictions
})

results.to_csv(
    "dataset/adwin_adaptive_predictions.csv",
    index=False
)

# Save detection locations
pd.DataFrame({
    "Drift_Index": drift_points
}).to_csv(
    "dataset/adwin_adaptive_detections.csv",
    index=False
)

print("\nADWIN adaptive results saved successfully!")
