import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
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
# Select Features
# =========================
X = df[['Min_Price', 'Max_Price', 'Year', 'Month']]
y = df['Modal_Price']

# =========================
# Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# =========================
# Model Training
# =========================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================
# Prediction
# =========================
y_pred = model.predict(X_test)

# =========================
# Evaluation
# =========================
mae = mean_absolute_error(y_test, y_pred)

print("📊 Model Performance")
print("MAE (Error):", round(mae, 2))

# =========================
# Sample Prediction
# =========================
sample = pd.DataFrame([[1000, 1500, 2025, 7]],
                        columns=['Min_Price', 'Max_Price', 'Year', 'Month'])  # Min, Max, Year, Month
predicted_price = model.predict(sample)

print("\n💰 Sample Prediction:")
print("Predicted Price:", round(predicted_price[0], 2))