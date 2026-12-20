
import pandas as pd
import numpy as np

from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

# Load forecasting dataset
data = pd.read_csv("dataset/forecasting_features.csv")

# Select features and target
features = ["Lag_1", "Lag_2", "Lag_4"]

X = data[features].values
y = data["Target"].values

# Chronological 80/20 split
split = int(len(data) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

# Scale features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize incremental learning model
model = SGDRegressor(
    max_iter=1000,
    tol=1e-3,
    random_state=42
)

# Initial training
model.fit(X_train, y_train)

predictions = []

# Predict and gradually update
for i in range(len(X_test)):

    prediction = model.predict(
        X_test[i].reshape(1, -1)
    )[0]

    predictions.append(prediction)

    # Update model using the newly observed actual value
    model.partial_fit(
        X_test[i].reshape(1, -1),
        np.array([y_test[i]])
    )

# Evaluate
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("INCREMENTAL LEARNING RESULTS")
print("-----------------------------")
print("Total test observations:", len(y_test))
print("MAE:", mae)
print("RMSE:", rmse)

# Save predictions
results = pd.DataFrame({
    "Actual_Demand": y_test,
    "Predicted_Demand": predictions
})

results.to_csv(
    "dataset/incremental_predictions.csv",
    index=False
)

print("\nIncremental predictions saved successfully!")
