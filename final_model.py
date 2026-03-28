import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# =========================
# Load Data
# =========================
df = pd.read_csv("cleaned_data.csv")
df['Price Date'] = pd.to_datetime(df['Price Date'])

# =========================
# Feature Engineering (fixed leakage)
# =========================
df['Year'] = df['Price Date'].dt.year
df['Month'] = df['Price Date'].dt.month
df['Price_Range'] = df['Max_Price'] - df['Min_Price']  # volatility feature
df['Price_Mid'] = (df['Min_Price'] + df['Max_Price']) / 2  # still useful as market signal

# Encode categorical columns
le_state = LabelEncoder()
le_district = LabelEncoder()
le_market = LabelEncoder()
le_commodity = LabelEncoder()
le_variety = LabelEncoder()
le_grade = LabelEncoder()

df['STATE_enc'] = le_state.fit_transform(df['STATE'].astype(str))
df['District_enc'] = le_district.fit_transform(df['District Name'].astype(str))
df['Market_enc'] = le_market.fit_transform(df['Market Name'].astype(str))
df['Commodity_enc'] = le_commodity.fit_transform(df['Commodity'].astype(str))
df['Variety_enc'] = le_variety.fit_transform(df['Variety'].astype(str))
df['Grade_enc'] = le_grade.fit_transform(df['Grade'].astype(str))

# =========================
# Features & Target
# =========================
# NOTE: Removed Min_Price & Max_Price as direct features (leakage)
# Using Price_Range and Price_Mid as derived signals instead
features = [
    'STATE_enc', 'District_enc', 'Market_enc',
    'Commodity_enc', 'Variety_enc', 'Grade_enc',
    'Year', 'Month', 'Price_Range', 'Price_Mid'
]

X = df[features]
y = df['Modal_Price']

# =========================
# Train / Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# XGBoost Model
# =========================
model = xgb.XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=0
)

model.fit(X_train, y_train)

# =========================
# Evaluation (this was missing before!)
# =========================
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"✅ MAE  : ₹{mae:.2f}")
print(f"✅ R²   : {r2:.4f}")

# =========================
# Prediction for a Farmer
# =========================
crop_name = input("\nEnter Crop (e.g., Rice, Potato): ")

if crop_name not in le_commodity.classes_:
    print("❌ Crop not found in dataset")
    exit()

state = input("Enter State: ")
district = input("Enter District: ")
market = input("Enter Market Name: ")
variety = input("Enter Variety (or press Enter to skip): ") or "FAQ"
grade = input("Enter Grade (or press Enter to skip): ") or "FAQ"
current_min = float(input("Enter current min price: "))
current_max = float(input("Enter current max price: "))

# Encode inputs safely
def safe_encode(le, val):
    if val in le.classes_:
        return le.transform([val])[0]
    return 0  # fallback for unseen labels

sample = pd.DataFrame([[
    safe_encode(le_state, state),
    safe_encode(le_district, district),
    safe_encode(le_market, market),
    safe_encode(le_commodity, crop_name),
    safe_encode(le_variety, variety),
    safe_encode(le_grade, grade),
    2025,
    7,
    current_max - current_min,
    (current_min + current_max) / 2
]], columns=features)

predicted_price = model.predict(sample)[0]
current_price = (current_min + current_max) / 2

print(f"\n💰 Predicted Modal Price : ₹{predicted_price:.2f}")
print(f"📍 Current Mid Price     : ₹{current_price:.2f}")

# =========================
# Advisory
# =========================
diff_pct = ((predicted_price - current_price) / current_price) * 100

print("\n📊 MARKET ADVISORY")
if diff_pct > 5:
    print(f"📈 HOLD / WAIT — Price may rise by ~{diff_pct:.1f}%")
elif diff_pct < -5:
    print(f"📉 SELL NOW — Price may fall by ~{abs(diff_pct):.1f}%")
else:
    print(f"➡️  NEUTRAL — Price likely stable (±{abs(diff_pct):.1f}%)")

    

# Feature importance
importance = model.feature_importances_
feat_df = pd.DataFrame({
    'Feature': features,
    'Importance': importance
}).sort_values('Importance', ascending=True)

# Plot
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(feat_df['Feature'], feat_df['Importance'], color='#4CAF50')
ax.set_xlabel('Importance Score')
ax.set_title('What Affects Crop Prices the Most?')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.show()
print(feat_df[::-1].to_string(index=False))