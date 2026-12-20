
import pandas as pd

# Load prediction files
baseline = pd.read_csv("dataset/baseline_predictions.csv")
incremental = pd.read_csv("dataset/incremental_predictions.csv")
rolling = pd.read_csv("dataset/rolling_window_predictions.csv")
adwin = pd.read_csv("dataset/adwin_adaptive_predictions.csv")

# Extract actual values
actual_baseline = baseline["Actual_Demand"]
actual_incremental = incremental["Actual_Demand"]
actual_rolling = rolling["Actual_Demand"]
actual_adwin = adwin["Actual_Demand"]

# Check consistency
checks = {
    "Baseline vs Incremental": actual_baseline.equals(actual_incremental),
    "Baseline vs Rolling Window": actual_baseline.equals(actual_rolling),
    "Baseline vs ADWIN Triggered": actual_baseline.equals(actual_adwin)
}

print("\nPREDICTION DATA VALIDATION")
print("=" * 45)

for comparison, result in checks.items():
    print(comparison + ":", "PASS" if result else "FAIL")

print("\nNumber of test observations:")
print("Baseline:", len(baseline))
print("Incremental:", len(incremental))
print("Rolling Window:", len(rolling))
print("ADWIN Triggered:", len(adwin))

if all(checks.values()):
    print("\nAll models use identical actual test values.")
else:
    print("\nWARNING: Actual test values do not match.")
