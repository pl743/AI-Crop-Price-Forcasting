import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb

# ── Load & prepare ────────────────────────────────────────
df = pd.read_csv("cleaned_data.csv")
df['Price Date'] = pd.to_datetime(df['Price Date'])
df['Year']        = df['Price Date'].dt.year
df['Month']       = df['Price Date'].dt.month
df['Price_Range'] = df['Max_Price'] - df['Min_Price']
df['Price_Mid']   = (df['Min_Price'] + df['Max_Price']) / 2

for col, key in [('STATE','STATE_enc'), ('District Name','District_enc'),
                 ('Market Name','Market_enc'), ('Commodity','Commodity_enc'),
                 ('Variety','Variety_enc'), ('Grade','Grade_enc')]:
    le = LabelEncoder()
    df[key] = le.fit_transform(df[col].astype(str))

features = ['STATE_enc','District_enc','Market_enc','Commodity_enc',
            'Variety_enc','Grade_enc','Year','Month','Price_Range','Price_Mid']

X, y = df[features], df['Modal_Price']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ── Train all 3 models ────────────────────────────────────
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost":           xgb.XGBRegressor(n_estimators=300, learning_rate=0.05,
                                          max_depth=6, subsample=0.8,
                                          colsample_bytree=0.8, random_state=42,
                                          verbosity=0)
}

results = {}
for name, model in models.items():
    print(f"Training {name}...")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    results[name] = {
        "MAE": round(mean_absolute_error(y_test, preds), 2),
        "R2":  round(r2_score(y_test, preds), 4)
    }

# ── Print table ───────────────────────────────────────────
print("\n" + "="*45)
print(f"{'Model':<20} {'MAE (₹)':>10} {'R² Score':>10}")
print("="*45)
for name, scores in results.items():
    print(f"{name:<20} {scores['MAE']:>10} {scores['R2']:>10}")
print("="*45)

# ── Plot comparison ───────────────────────────────────────
names = list(results.keys())
maes  = [results[n]['MAE'] for n in names]
r2s   = [results[n]['R2'] * 100 for n in names]
colors = ['#90A4AE', '#66BB6A', '#2E7D32']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Model Comparison — Kisan Mitra Crop Price Predictor',
             fontsize=14, fontweight='bold', y=1.02)

# MAE chart
bars1 = ax1.bar(names, maes, color=colors, width=0.5, edgecolor='none')
ax1.set_title('MAE — Lower is Better', fontweight='bold')
ax1.set_ylabel('Mean Absolute Error (₹)')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
for bar, val in zip(bars1, maes):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
             f'₹{val}', ha='center', fontweight='bold', fontsize=11)
ax1.set_ylim(0, max(maes) * 1.2)

# R² chart
bars2 = ax2.bar(names, r2s, color=colors, width=0.5, edgecolor='none')
ax2.set_title('R² Score — Higher is Better', fontweight='bold')
ax2.set_ylabel('R² Score (%)')
ax2.set_ylim(0, 100)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
for bar, val in zip(bars2, r2s):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}%', ha='center', fontweight='bold', fontsize=11)

# Highlight winner
for ax in [ax1, ax2]:
    ax.get_xticklabels()[-1].set_color('#2E7D32')
    ax.get_xticklabels()[-1].set_fontweight('bold')

# ── Cross Validation (5-fold) ─────────────────────────────
print("\n⏳ Running 5-fold cross validation...")

from sklearn.model_selection import cross_val_score

rf_model_cv  = RandomForestRegressor(n_estimators=100, random_state=42)
xgb_model_cv = xgb.XGBRegressor(n_estimators=300, learning_rate=0.05,
                                  max_depth=6, subsample=0.8,
                                  colsample_bytree=0.8, random_state=42,
                                  verbosity=0)

rf_scores  = cross_val_score(rf_model_cv,  X, y, cv=5, scoring='neg_mean_absolute_error')
xgb_scores = cross_val_score(xgb_model_cv, X, y, cv=5, scoring='neg_mean_absolute_error')

print("\n" + "="*40)
print("5-Fold Cross Validation Results")
print("="*40)
print(f"Random Forest MAE : ₹{-rf_scores.mean():.2f} ± {rf_scores.std():.2f}")
print(f"XGBoost MAE       : ₹{-xgb_scores.mean():.2f} ± {xgb_scores.std():.2f}")
print("="*40)

if -xgb_scores.mean() < -rf_scores.mean():
    print("✅ XGBoost wins on cross-validation!")
else:
    print("⚠️  Random Forest wins on cross-validation too")

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n✅ Saved: model_comparison.png")

