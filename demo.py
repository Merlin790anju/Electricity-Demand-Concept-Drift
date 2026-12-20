
import pandas as pd
import os

print("\n" + "=" * 65)
print(" ELECTRICITY DEMAND FORECASTING - PROJECT DEMONSTRATION")
print("=" * 65)

# 1. Dataset information
data = pd.read_csv("dataset/processed_electricity.csv")

data["Timestamp"] = pd.to_datetime(data["Timestamp"])

print("\n1. DATASET INFORMATION")
print("-" * 40)
print("Total observations:", len(data))
print("Date range:", data["Timestamp"].min(), "to", data["Timestamp"].max())

# 2. Drift detector results
adwin = pd.read_csv("dataset/adwin_results.csv")
page_hinkley = pd.read_csv("dataset/page_hinkley_normalized_results.csv")

print("\n2. CONCEPT DRIFT DETECTION")
print("-" * 40)
print("ADWIN detections:", int(adwin["Drift_Detected"].sum()))
print("Page-Hinkley detections:", int(page_hinkley["Drift_Detected"].sum()))
# 3. Model comparison
comparison = pd.read_csv("dataset/final_model_comparison.csv")

print("\n3. OVERALL MODEL PERFORMANCE")
print("-" * 40)

overall = comparison[comparison["Period"] == "Overall"]
print(overall.to_string(index=False))

# 4. ADWIN-triggered adaptation
detections = pd.read_csv("dataset/adwin_adaptive_detections.csv")

print("\n4. ADWIN-TRIGGERED ADAPTATION")
print("-" * 40)
print("Triggered updates:", len(detections))

# 5. Final graph
graph = "dataset/final_model_comparison.png"

print("\n5. FINAL GRAPH")
print("-" * 40)

if os.path.exists(graph):
    print("Final comparison graph: Available")
    print("Location:", graph)
else:
    print("Final comparison graph: Not found")

print("\n" + "=" * 65)
print(" DEMONSTRATION SUMMARY COMPLETED")
print("=" * 65)
