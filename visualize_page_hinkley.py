import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv(
    "dataset/page_hinkley_normalized_results.csv"
)

plt.figure(figsize=(14, 6))

plt.plot(
    data.index,
    data["Absolute_Error"],
    label="Absolute Prediction Error",
    alpha=0.7
)

drift_points = data.index[
    data["Drift_Detected"]
]

plt.scatter(
    drift_points,
    data.loc[drift_points, "Absolute_Error"],
    color="red",
    s=12,
    label="Page-Hinkley Detection"
)

plt.title("Page-Hinkley Concept Drift Detection")
plt.xlabel("Observation")
plt.ylabel("Absolute Prediction Error")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    "dataset/page_hinkley_visualization.png"
)

plt.show()