
import pandas as pd

files = {
    "Baseline": "dataset/baseline_predictions.csv",
    "Incremental SGD": "dataset/incremental_predictions.csv",
    "Rolling Window RF": "dataset/rolling_window_predictions.csv",
    "ADWIN Triggered": "dataset/adwin_adaptive_predictions.csv"
}

print("\nMISSING VALUE VALIDATION")
print("=" * 45)

all_valid = True

for name, path in files.items():

    data = pd.read_csv(path)

    missing = data.isnull().sum().sum()

    print(f"\n{name}")
    print("Rows:", len(data))
    print("Missing values:", missing)

    if missing > 0:
        all_valid = False

if all_valid:
    print("\nPASS: No missing values in prediction files.")
else:
    print("\nWARNING: Missing values detected.")
