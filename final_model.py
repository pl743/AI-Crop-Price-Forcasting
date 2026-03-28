import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

# =========================
# Load Data
# =========================
df = pd.read_csv("cleaned_data.csv")

# Convert date
df['Price Date'] = pd.to_datetime(df['Price Date'])

# =========================
# 🔥 USER INPUT (Crop)
# =========================
crop_name = input("Enter Crop (e.g., Potato, Onion): ")

# Filter data for that crop
df = df[df['Commodity'] == crop_name]

# Check if data exists
if df.empty:
    print("❌ Crop not found in dataset")
    exit()

# =========================
# Feature Engineering
# =========================
df['Year'] = df['Price Date'].dt.year
df['Month'] = df['Price Date'].dt.month

# Features
X = df[['Min_Price', 'Max_Price', 'Year', 'Month']]
y = df['Modal_Price']

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# =========================
# User price input
# =========================
current_min = float(input("Enter current min price: "))
current_max = float(input("Enter current max price: "))

year = 2025
month = 7

current_price = (current_min + current_max) / 2

sample = pd.DataFrame([[current_min, current_max, year, month]],
                      columns=['Min_Price', 'Max_Price', 'Year', 'Month'])

# Prediction
predicted_price = model.predict(sample)[0]

print("\n💰 Predicted Price:", round(predicted_price, 2))
print("📍 Current Price:", current_price)

# =========================
# Advisory
# =========================
print("\n📊 MARKET ADVISORY")

if predicted_price > current_price:
    print("📈 HOLD / WAIT - Prices may increase")
else:
    print("📉 SELL NOW - Prices may decrease")