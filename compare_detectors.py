import pandas as pd

adwin = pd.read_csv("dataset/adwin_results.csv")
ph = pd.read_csv("dataset/page_hinkley_normalized_results.csv")

print("DETECTOR COMPARISON")
print("-------------------")

print("Total observations:", len(adwin))
print("ADWIN detections:", adwin["Drift_Detected"].sum())
print("Page-Hinkley detections:", ph["Drift_Detected"].sum())

print("\nADWIN detection percentage:",
      round(adwin["Drift_Detected"].mean() * 100, 2), "%")

print("Page-Hinkley detection percentage:",
      round(ph["Drift_Detected"].mean() * 100, 2), "%")