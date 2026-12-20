import pandas as pd

print("Loading electricity dataset...")

# Load original dataset
data = pd.read_csv(
    "dataset/LD2011_2014.txt",
    sep=";",
    decimal=","
)

# Convert timestamp
data.rename(columns={"Unnamed: 0": "Timestamp"}, inplace=True)
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

# Keep complete years 2011-2014
data = data[data["Timestamp"].dt.year.between(2011, 2014)].copy()

# Identify customer columns
customer_columns = data.columns.drop("Timestamp")

# Find customers active in every year
active_each_year = []

for year in range(2011, 2015):
    yearly_data = data[data["Timestamp"].dt.year == year]

    active = set(
        customer_columns[
            (yearly_data[customer_columns] > 0).any()
        ]
    )

    active_each_year.append(active)

common_customers = sorted(set.intersection(*active_each_year))

print("Common customers:", len(common_customers))

# Calculate demand using the fixed customer group
data["Total_Demand"] = data[common_customers].sum(axis=1)

# Keep required columns
processed_data = data[["Timestamp", "Total_Demand"]].copy()
# Handle known daylight-saving-time anomalies
dst_dates = pd.to_datetime([
    "2012-03-25",
    "2013-03-31",
    "2014-03-30"
])

processed_data = processed_data.set_index("Timestamp")

dst_mask = (
    processed_data.index.normalize().isin(dst_dates)
    & (processed_data.index.hour == 1)
)

print("Anomalous readings identified:", dst_mask.sum())

processed_data.loc[dst_mask, "Total_Demand"] = float("nan")

processed_data["Total_Demand"] = (
    processed_data["Total_Demand"].interpolate(method="time")
)

processed_data = processed_data.reset_index()

print("Missing values after interpolation:",
      processed_data["Total_Demand"].isna().sum())

# Save processed dataset
processed_data.to_csv(
    "dataset/processed_electricity.csv",
    index=False
)

print("\nFIXED-CUSTOMER PREPROCESSING COMPLETED!")
print(processed_data.head())
print("\nDataset shape:", processed_data.shape)
print("\nYearly average demand:")
print(
    processed_data.groupby(
        processed_data["Timestamp"].dt.year
    )["Total_Demand"].mean()
)


import matplotlib.pyplot as plt

plt.figure(figsize=(14, 5))

plt.plot(
    processed_data["Timestamp"],
    processed_data["Total_Demand"]
)

plt.title("Electricity Demand (159 Fixed Customers)")
plt.xlabel("Date")
plt.ylabel("Electricity Demand")
plt.grid(True)

plt.tight_layout()
plt.show()

zero_demand = processed_data[
    processed_data["Total_Demand"] == 0
]

print("\nZERO DEMAND RECORDS:")
print(zero_demand)
print("\nNumber of zero records:", len(zero_demand))

print("\n10 LOWEST DEMAND READINGS:")
print(
    processed_data.nsmallest(10, "Total_Demand")
)


print("\nDEMAND AROUND UNUSUAL READINGS:")

dates = [
    "2012-03-25",
    "2013-03-31",
    "2014-03-30"
]

for date in dates:
    print("\nDate:", date)

    start = pd.Timestamp(date)
    end = start + pd.Timedelta(hours=3)

    print(
        processed_data[
            (processed_data["Timestamp"] >= start) &
            (processed_data["Timestamp"] <= end)
        ]
    )