import pandas as pd

# 1. Load dataset
df = pd.read_csv("Agriculture_price_dataset.csv")

# 2. Basic info
print(df.info())
print(df.head())

# 3. Remove duplicates
df = df.drop_duplicates()

# 4. Handle missing values
print(df.isnull().sum())

# Option 1: Drop missing rows
df = df.dropna()

# OR Option 2 (better):
# df['Modal_Price'].fillna(df['Modal_Price'].mean(), inplace=True)

# 5. Fix Date column
df['Price Date'] = pd.to_datetime(df['Price Date'], errors='coerce')

# 6. Drop invalid dates
df = df.dropna(subset=['Price Date'])

# 7. Convert prices to numeric
df['Min_Price'] = pd.to_numeric(df['Min_Price'], errors='coerce')
df['Max_Price'] = pd.to_numeric(df['Max_Price'], errors='coerce')
df['Modal_Price'] = pd.to_numeric(df['Modal_Price'], errors='coerce')

# 8. Remove rows with invalid prices
df = df.dropna(subset=['Min_Price', 'Max_Price', 'Modal_Price'])

# 9. Save cleaned dataset
df.to_csv("cleaned_data.csv", index=False)

print("✅ Data Cleaning Done!")