import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# =========================
# Load Data
# =========================
df = pd.read_csv("cleaned_data.csv")

# Convert date
df['Price Date'] = pd.to_datetime(df['Price Date'])

# =========================
# Feature Engineering
# =========================
df['Year'] = df['Price Date'].dt.year
df['Month'] = df['Price Date'].dt.month

# =========================
# Features & Target
# =========================
X = df[['Min_Price', 'Max_Price', 'Year', 'Month']]
y = df['Modal_Price']

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================
# Model Training (Random Forest)
# =========================
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# =========================
# Evaluation
# =========================
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print("📊 Model Performance")
print("MAE:", round(mae, 2))

# =========================
# Sample Input (Current Market Data)
# =========================
current_min = 1000
current_max = 1500
year = 2025
month = 7

current_price = (current_min + current_max) / 2  # simple approx

sample = pd.DataFrame([[current_min, current_max, year, month]],
                      columns=['Min_Price', 'Max_Price', 'Year', 'Month'])

# =========================
# Prediction
# =========================
predicted_price = model.predict(sample)[0]

print("\n💰 Predicted Price:", round(predicted_price, 2))
print("📍 Current Approx Price:", current_price)

# =========================
# 🔥 ADVISORY SYSTEM
# =========================
print("\n📊 MARKET ADVISORY")

if predicted_price > current_price:
    print("📈 Advice: HOLD / WAIT - Prices may increase")
elif predicted_price < current_price:
    print("📉 Advice: SELL NOW - Prices may decrease")
else:
    print("⚖️ Advice: STABLE - No major change expected")