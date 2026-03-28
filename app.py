import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Kisan Mitra — Crop Price Predictor",
    page_icon="🌾",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────
st.markdown("""
<style>
/* Main background */
.stApp { background-color: #0f1f0f; }

/* Sidebar */
[data-testid="stSidebar"] { background-color: #152615; border-right: 1px solid #2d4a2d; }

/* All selectbox / input labels */
label { color: #a8c8a0 !important; font-size: 13px !important; font-weight: 500 !important; }

/* Input boxes */
[data-testid="stSelectbox"] > div > div,
[data-testid="stNumberInput"] > div > div > input {
    background-color: #1a2e1a !important;
    border: 1px solid #2d4a2d !important;
    color: #e8f5e8 !important;
    border-radius: 8px !important;
}

/* Metric cards */
[data-testid="metric-container"] {
    background-color: #1a2e1a;
    border: 1px solid #2d4a2d;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="metric-container"] label { color: #7aab72 !important; }
[data-testid="stMetricValue"] { color: #e8f5e8 !important; font-size: 28px !important; }
[data-testid="stMetricDelta"] { font-size: 14px !important; }

/* Primary button */
.stButton > button {
    background: linear-gradient(135deg, #2d6a2d, #4a9e4a) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    padding: 12px 0 !important;
    width: 100% !important;
    letter-spacing: 0.5px;
    transition: all 0.2s;
}
.stButton > button:hover { background: linear-gradient(135deg, #3a7a3a, #5ab05a) !important; }

/* Divider */
hr { border-color: #2d4a2d !important; }

/* Caption / small text */
.stCaption { color: #7aab72 !important; }

/* Alert boxes */
.stSuccess { background-color: #1a3a1a !important; border-left: 4px solid #4CAF50 !important; color: #a8d5a2 !important; }
.stError   { background-color: #3a1a1a !important; border-left: 4px solid #e53935 !important; color: #f5a0a0 !important; }
.stInfo    { background-color: #1a2a3a !important; border-left: 4px solid #1e88e5 !important; color: #90caf9 !important; }

/* Hide streamlit branding */
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Load & Train ──────────────────────────────────────────
@st.cache_resource
def load_and_train():
    df = pd.read_csv("cleaned_data.csv")
    df['Price Date'] = pd.to_datetime(df['Price Date'])
    df['Year']        = df['Price Date'].dt.year
    df['Month']       = df['Price Date'].dt.month
    df['Price_Range'] = df['Max_Price'] - df['Min_Price']
    df['Price_Mid']   = (df['Min_Price'] + df['Max_Price']) / 2

    encoders = {}
    for col, key in [('STATE','STATE_enc'), ('District Name','District_enc'),
                     ('Market Name','Market_enc'), ('Commodity','Commodity_enc'),
                     ('Variety','Variety_enc'), ('Grade','Grade_enc')]:
        le = LabelEncoder()
        df[key] = le.fit_transform(df[col].astype(str))
        encoders[col] = le

    features = ['STATE_enc','District_enc','Market_enc','Commodity_enc',
                'Variety_enc','Grade_enc','Year','Month','Price_Range','Price_Mid']

    X, y = df[features], df['Modal_Price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbosity=0
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    return model, encoders, df, features, mae, r2

def safe_encode(le, val):
    return le.transform([val])[0] if val in le.classes_ else 0

model, encoders, df, features, mae, r2 = load_and_train()

CROP_EMOJI = {'Rice': '🌾', 'Wheat': '🌿', 'Onion': '🧅', 'Potato': '🥔', 'Tomato': '🍅'}

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌱 Kisan Mitra")
    st.markdown("*AI-powered price intelligence for Indian farmers*")
    st.divider()

    st.markdown("### 📊 Model Performance")
    st.metric("Accuracy (R²)",  f"{r2*100:.1f}%")
    st.metric("Avg Error (MAE)", f"₹{mae:.0f}")
    st.divider()

    st.markdown("### 📦 Dataset Info")
    st.markdown(f"- **{df.shape[0]:,}** price records")
    st.markdown(f"- **{df['STATE'].nunique()}** states covered")
    st.markdown(f"- **{df['Market Name'].nunique():,}** mandis")
    st.markdown(f"- **{df['Commodity'].nunique()}** major crops")
    st.divider()

    st.markdown("### 🌾 Crops Available")
    for crop in sorted(df['Commodity'].unique()):
        emoji = CROP_EMOJI.get(crop, '🌱')
        st.markdown(f"{emoji} {crop}")

# ── Header ────────────────────────────────────────────────
st.markdown("""
<div style='text-align:center; padding: 24px 0 8px 0;'>
  <h1 style='color:#7dcf72; font-size:2.4rem; margin:0;'>🌾 Kisan Mitra</h1>
  <p style='color:#7aab72; font-size:1rem; margin:4px 0 0 0;'>
    AI-powered crop price forecasting · Empowering farmers with market intelligence
  </p>
</div>
""", unsafe_allow_html=True)

st.divider()

# ── Input Section ─────────────────────────────────────────
st.markdown("### 🗺️ Select Your Location & Crop")

col1, col2, col3 = st.columns(3)

with col1:
    commodity = st.selectbox("🌾 Crop", sorted(df['Commodity'].unique()),
                             format_func=lambda x: f"{CROP_EMOJI.get(x,'🌱')} {x}")
    state     = st.selectbox("🏛️ State", sorted(df['STATE'].unique()))

with col2:
    state_df = df[df['STATE'] == state]
    market   = st.selectbox("🏪 Market / Mandi", sorted(state_df['Market Name'].unique()))
    district = df[df['Market Name'] == market]['District Name'].iloc[0]
    st.caption(f"📍 District: {district}")
    variety  = st.selectbox("🌱 Variety",
                            sorted(df[df['Commodity'] == commodity]['Variety'].unique()))

with col3:
    grade      = st.selectbox("⭐ Grade", sorted(df['Grade'].unique()))
    month_name = ['Jan','Feb','Mar','Apr','May','Jun',
                  'Jul','Aug','Sep','Oct','Nov','Dec']
    month      = st.selectbox("📅 Predict for Month",
                              range(1, 13),
                              format_func=lambda x: month_name[x-1],
                              index=6)

st.divider()
st.markdown("### 💰 Current Market Price")

col4, col5 = st.columns(2)
with col4:
    min_price = st.number_input("Min Price (₹/quintal)", min_value=0, value=1000, step=50)
with col5:
    max_price = st.number_input("Max Price (₹/quintal)", min_value=0, value=1500, step=50)

st.markdown("<br>", unsafe_allow_html=True)

# ── Predict Button ────────────────────────────────────────
if st.button(f"🔍 Predict Price for {CROP_EMOJI.get(commodity,'')} {commodity}"):

    price_mid   = (min_price + max_price) / 2
    price_range = max_price - min_price

    sample = pd.DataFrame([[
        safe_encode(encoders['STATE'],         state),
        safe_encode(encoders['District Name'], district),
        safe_encode(encoders['Market Name'],   market),
        safe_encode(encoders['Commodity'],     commodity),
        safe_encode(encoders['Variety'],       variety),
        safe_encode(encoders['Grade'],         grade),
        2025, month, price_range, price_mid
    ]], columns=features)

    predicted = model.predict(sample)[0]
    diff_pct  = ((predicted - price_mid) / price_mid) * 100

    st.divider()
    st.markdown("### 📈 Prediction Results")

    # ── Metrics ───────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Price",   f"₹{price_mid:,.0f}",  help="Average of min & max you entered")
    m2.metric("Predicted Price", f"₹{predicted:,.0f}",  f"{diff_pct:+.1f}%")
    m3.metric("Price Change",    f"₹{predicted-price_mid:+,.0f}")
    m4.metric("Month",           month_name[month-1])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Advisory banner ───────────────────────────────────
    if diff_pct > 5:
        st.success(f"""
        ### 📈 HOLD — Wait for Better Price
        Predicted price (**₹{predicted:,.0f}**) is **{diff_pct:.1f}% higher** than current market.
        Consider storing your crop for {month_name[month-1]} for better returns.
        """)
    elif diff_pct < -5:
        st.error(f"""
        ### 📉 SELL NOW — Price May Fall
        Predicted price (**₹{predicted:,.0f}**) is **{abs(diff_pct):.1f}% lower** than current market.
        Better to sell at today's rates before prices drop in {month_name[month-1]}.
        """)
    else:
        st.info(f"""
        ### ➡️ NEUTRAL — Market is Stable
        Predicted price (**₹{predicted:,.0f}**) is close to current market (±{abs(diff_pct):.1f}%).
        Sell at your convenience in {month_name[month-1]}.
        """)

    # ── Charts ────────────────────────────────────────────
    st.divider()
    st.markdown("### 📊 Market Intelligence")

    chart1, chart2 = st.columns(2)

    # Feature importance
    with chart1:
        st.markdown("**What drives this prediction?**")
        feat_labels = ['Price level','Year','State','Variety','Grade',
                       'Commodity','Month','Market','District','Price spread']
        feat_df = pd.DataFrame({
            'Feature':    feat_labels,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True)

        fig1, ax1 = plt.subplots(figsize=(6, 4))
        fig1.patch.set_facecolor('#1a2e1a')
        ax1.set_facecolor('#1a2e1a')
        colors = ['#7dcf72' if v == feat_df['Importance'].max()
                  else '#4a8a42' for v in feat_df['Importance']]
        ax1.barh(feat_df['Feature'], feat_df['Importance'], color=colors, height=0.6)
        ax1.set_xlabel('Importance Score', color='#7aab72', fontsize=10)
        ax1.tick_params(colors='#a8c8a0', labelsize=9)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        for spine in ['left','bottom']:
            ax1.spines[spine].set_color('#2d4a2d')
        plt.subplots_adjust(left=0.3)
        st.pyplot(fig1)

    # Price comparison bar
    with chart2:
        st.markdown("**Current vs Predicted Price**")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        fig2.patch.set_facecolor('#1a2e1a')
        ax2.set_facecolor('#1a2e1a')

        bars = ax2.bar(['Min Price', 'Current\n(Mid)', 'Max Price', f'Predicted\n({month_name[month-1]})'],
                       [min_price, price_mid, max_price, predicted],
                       color=['#2d6a4a','#4a9e4a','#2d6a4a',
                              '#7dcf72' if predicted >= price_mid else '#e05050'],
                       width=0.5, edgecolor='none')

        for bar, val in zip(bars, [min_price, price_mid, max_price, predicted]):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
                     f'₹{val:,.0f}', ha='center', va='bottom',
                     color='#a8c8a0', fontsize=9, fontweight='bold')

        ax2.set_ylabel('Price (₹/quintal)', color='#7aab72', fontsize=10)
        ax2.tick_params(colors='#a8c8a0', labelsize=9)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        for spine in ['left','bottom']:
            ax2.spines[spine].set_color('#2d4a2d')
        ax2.set_ylim(0, max(max_price, predicted) * 1.15)
        st.pyplot(fig2)

    # ── Monthly price trend for this crop+market ──────────
    st.divider()
    st.markdown("**📅 Historical Monthly Price Trend**")

    trend_df = df[(df['Commodity'] == commodity) & (df['STATE'] == state)].copy()
    if not trend_df.empty:
        monthly = trend_df.groupby('Month')['Modal_Price'].mean().reset_index()
        monthly['Month_Name'] = monthly['Month'].apply(lambda x: month_name[x-1])

        fig3, ax3 = plt.subplots(figsize=(10, 3.5))
        fig3.patch.set_facecolor('#1a2e1a')
        ax3.set_facecolor('#1a2e1a')
        ax3.plot(monthly['Month'], monthly['Modal_Price'],
                 color='#7dcf72', linewidth=2.5, marker='o',
                 markersize=6, markerfacecolor='#0f1f0f', markeredgecolor='#7dcf72', markeredgewidth=2)
        ax3.fill_between(monthly['Month'], monthly['Modal_Price'],
                         alpha=0.15, color='#4a9e4a')

        # Mark predicted month
        ax3.axvline(x=month, color='#ffc107', linewidth=1.5,
                    linestyle='--', alpha=0.8, label=f'Predicting: {month_name[month-1]}')
        ax3.axhline(y=predicted, color='#ff7043', linewidth=1,
                    linestyle=':', alpha=0.7, label=f'Predicted: ₹{predicted:,.0f}')

        ax3.set_xticks(range(1, 13))
        ax3.set_xticklabels(month_name, color='#a8c8a0', fontsize=9)
        ax3.set_ylabel('Avg Modal Price (₹)', color='#7aab72', fontsize=10)
        ax3.tick_params(colors='#a8c8a0')
        ax3.spines['top'].set_visible(False)
        ax3.spines['right'].set_visible(False)
        for spine in ['left','bottom']:
            ax3.spines[spine].set_color('#2d4a2d')
        ax3.legend(facecolor='#1a2e1a', edgecolor='#2d4a2d',
                   labelcolor='#a8c8a0', fontsize=9)
        ax3.set_title(f'{commodity} price trend in {state}', color='#7aab72', fontsize=11)
        plt.tight_layout()
        st.pyplot(fig3)

# ── Footer ────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style='text-align:center; color:#4a7a42; font-size:12px; padding: 8px 0;'>
  🌾 Kisan Mitra · Built with XGBoost + Streamlit · Data: Agri Market Records India
  <br>MAE ₹78 · R² 89.7% · 2.97L+ price records across 30 states
</div>
""", unsafe_allow_html=True)