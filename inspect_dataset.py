import pandas as pd

# Dataset file path
file_path = "dataset/LD2011_2014.txt"

# Read the dataset
data = pd.read_csv(file_path, sep=";", decimal=",")

# Display basic information
print("\nDATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 rows:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nDataset information:")
print(data.info())

print("\nFirst 5 timestamp values:")
print(data.iloc[:5, 0])

print("\nFirst 5 electricity readings:")
print(data.iloc[:5, 1:6])

print("\nMissing values:")
print(data.isnull().sum().sum())


# Check non-zero readings for each customer
consumption = data.iloc[:, 1:]

nonzero_counts = (consumption != 0).sum()

print("\nTop 10 customers with non-zero readings:")
print(nonzero_counts.sort_values(ascending=False).head(10))

# Select the customer with the most non-zero readings
selected_customer = nonzero_counts.idxmax()

print("\nSelected customer:", selected_customer)
print("Non-zero readings:", nonzero_counts.max())

print("\nDate range:")
print(data.iloc[0, 0], "to", data.iloc[-1, 0])

print("\nTop 10 customers:")
print(nonzero_counts.sort_values(ascending=False).head(10).to_string())

print("\nSelected customer statistics:")
print(consumption[selected_customer].describe())

print("\nZero readings:")
print((consumption[selected_customer] == 0).sum())

import pandas as pd

data = pd.read_csv(
    "dataset/LD2011_2014.txt",
    sep=";",
    decimal=","
)

data.rename(columns={"Unnamed: 0": "Timestamp"}, inplace=True)
data["Timestamp"] = pd.to_datetime(data["Timestamp"])

customer_columns = data.columns.drop("Timestamp")

data["Year"] = data["Timestamp"].dt.year

# Count customers with non-zero readings at each timestamp
data["Active_Customers"] = (
    data[customer_columns] > 0
).sum(axis=1)

print("\nAVERAGE ACTIVE CUSTOMERS PER YEAR:")
print(data.groupby("Year")["Active_Customers"].mean())

print("\nYEARLY CUSTOMER PARTICIPATION:")
print(data.groupby("Year")["Active_Customers"].describe())

# Identify customers with readings in every full year
full_year_data = data[data["Year"].between(2011, 2014)]

active_each_year = {}

for year in range(2011, 2015):
    yearly_data = full_year_data[full_year_data["Year"] == year]

    active_customers = set(
        yearly_data[customer_columns].columns[
            (yearly_data[customer_columns] > 0).any()
        ]
    )

    active_each_year[year] = active_customers

# Find common customers
common_customers = set.intersection(
    *active_each_year.values()
)

print("\nCUSTOMERS ACTIVE IN ALL FOUR YEARS:")
print("Number of common customers:", len(common_customers))
print("Customer IDs:", sorted(common_customers))