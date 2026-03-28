import pandas as pd
import matplotlib.pyplot as plt

# =========================
# Load Data
# =========================
df = pd.read_csv("cleaned_data.csv")

# Convert date
df['Price Date'] = pd.to_datetime(df['Price Date'])

# =========================
# Remove Outliers
# =========================
df = df[df['Modal_Price'] < 100000]

# =========================
# 1. Daily Average Trend (BEST GRAPH 🔥)
# =========================
daily_avg = df.groupby('Price Date')['Modal_Price'].mean()

plt.figure()
daily_avg.plot()
plt.title("Daily Average Price Trend")
plt.xlabel("Date")
plt.ylabel("Average Price")
plt.show()

# =========================
# 2. Single Crop Trend
# =========================
crop_name = "Potato"   # change if needed

df_crop = df[df['Commodity'] == crop_name]
df_crop = df_crop.sort_values('Price Date')

plt.figure()
plt.plot(df_crop['Price Date'], df_crop['Modal_Price'])
plt.title(f"{crop_name} Price Trend")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# =========================
# 3. Crop + Market Trend (MOST IMPORTANT 🔥)
# =========================
market_name = "Azadpur"   # change if needed

df_filtered = df[
    (df['Commodity'] == crop_name) &
    (df['Market Name'] == market_name)
]

df_filtered = df_filtered.sort_values('Price Date')

plt.figure()
plt.plot(df_filtered['Price Date'], df_filtered['Modal_Price'])
plt.title(f"{crop_name} Price Trend - {market_name} Market")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# =========================
# 4. Top 5 Crops
# =========================
top_crops = df['Commodity'].value_counts().head(5)

plt.figure()
top_crops.plot(kind='bar')
plt.title("Top 5 Crops in Dataset")
plt.xlabel("Crop")
plt.ylabel("Count")
plt.show()

# =========================
# 5. Top 5 States (Average Price)
# =========================
state_price = df.groupby('STATE')['Modal_Price'].mean().sort_values(ascending=False).head(5)

plt.figure()
state_price.plot(kind='bar')
plt.title("Top 5 States by Average Price")
plt.xlabel("STATE")
plt.ylabel("Average Price")
plt.show()

# =========================
# 6. Monthly Trend (Seasonality)
# =========================
df['Month'] = df['Price Date'].dt.month

monthly_trend = df.groupby('Month')['Modal_Price'].mean()

plt.figure()
monthly_trend.plot()
plt.title("Monthly Average Price Trend")
plt.xlabel("Month")
plt.ylabel("Average Price")
plt.show()

# =========================
# 7. Additional Insights
# =========================
print("\n📊 BASIC INSIGHTS")
print("Top Crop:", df['Commodity'].value_counts().idxmax())
print("Most Expensive State:", df.groupby('STATE')['Modal_Price'].mean().idxmax())
print("Average Price:", round(df['Modal_Price'].mean(), 2))

print("\n✅ EDA Completed Successfully!")