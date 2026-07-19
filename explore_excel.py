import pandas as pd

# Path to the Excel file
file_path = "data/Lab Session Data.xlsx"

# Load only the Purchase data worksheet
purchase_data = pd.read_excel(file_path, sheet_name="Purchase data")

# Display the first 5 rows
print("\nFirst Five Rows:\n")
print(purchase_data.head())

# Display the column names
print("\nColumn Names:\n")
print(purchase_data.columns.tolist())

# Display the dimensions (rows, columns)
print("\nDataset Shape:")
print(purchase_data.shape)

# Display data types
print("\nData Types:\n")
print(purchase_data.dtypes)