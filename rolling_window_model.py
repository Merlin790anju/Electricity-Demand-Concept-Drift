
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

data = pd.read_csv("dataset/forecasting_features.csv")

features = ["Lag_1", "Lag_2", "Lag_4"]

X = data[features].values
y = data["Target"].values

split = int(len(data) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

window_size = 2000
retrain_interval = 2000

model = RandomForestRegressor(
    n_estimators=50,
    random_state=42,
    n_jobs=1
)

model.fit(X_train, y_train)

predictions = []

for i in range(len(X_test)):

    prediction = model.predict(
        X_test[i].reshape(1, -1)
    )[0]

    predictions.append(prediction)

    if (i + 1) % retrain_interval == 0:

        end = split + i + 1
        start = end - window_size

        model.fit(X[start:end], y[start:end])

    if (i + 1) % 5000 == 0:
        print("Processed:", i + 1, "/", len(X_test))

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

print("\nROLLING-WINDOW RESULTS")
print("----------------------")
print("Test observations:", len(y_test))
print("Window size:", window_size)
print("Retraining interval:", retrain_interval)
print("MAE:", mae)
print("RMSE:", rmse)

results = pd.DataFrame({
    "Actual_Demand": y_test,
    "Predicted_Demand": predictions
})

results.to_csv(
    "dataset/rolling_window_predictions.csv",
    index=False
)

print("\nResults saved successfully!")
