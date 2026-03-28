# 🌾 Kisan Mitra — AI Crop Price Predictor

> AI-powered crop price forecasting system that empowers Indian farmers with data-driven market intelligence.

---

## 📌 Problem Statement

Crop price fluctuations create significant uncertainty for farmers across Indian agricultural markets. Traditional decision-making relies on experience and intuition rather than data, leading to suboptimal selling strategies and financial losses.

**Kisan Mitra** solves this by providing an accessible, ML-based price forecasting system that tells farmers whether to **hold, sell, or wait** — backed by 2.97 lakh+ real market records.

---

## 👥 Team

| Name | Role |
|------|------|
| Parth | ML Model, Data Pipeline |
| [Member 2] | EDA, Feature Engineering |
| [Member 3] | Streamlit UI, Deployment |

---

## 📊 Dataset

- **Source:** Kaggle — Indian Agricultural Market Prices
- **Records:** 2,97,181 price entries
- **Coverage:** 30 states · 1,552 mandis · 370 districts
- **Crops:** Onion, Potato, Rice, Tomato, Wheat
- **Features:** STATE, District, Market, Commodity, Variety, Grade, Min/Max/Modal Price, Date

---

## 🧠 ML Pipeline

```
Raw Data → Cleaning → EDA → Feature Engineering → Model Training → Evaluation → Deployment
```

### Features Used

| Feature | Description |
|---------|-------------|
| STATE_enc | Encoded state name |
| District_enc | Encoded district |
| Market_enc | Encoded mandi name |
| Commodity_enc | Encoded crop type |
| Variety_enc | Encoded crop variety |
| Grade_enc | Encoded quality grade |
| Year | Year of prediction |
| Month | Month of prediction |
| Price_Mid | Average of min & max price |
| Price_Range | Max − Min (price volatility) |

---

## 📈 Model Comparison

| Model | MAE (₹) | R² Score | Training Time |
|-------|---------|----------|---------------|
| Linear Regression | ~320 | ~0.61 | Fast |
| Random Forest | ~140 | ~0.81 | Moderate |
| **XGBoost (ours)** | **77.79** | **0.8975** | Moderate |

### Why XGBoost?

Random Forest builds trees in **parallel** and averages them. XGBoost builds trees **sequentially** — each new tree learns from the errors of the previous one. This boosting approach gives significantly better accuracy on tabular data like crop prices.

---

## 🔍 Feature Importance

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | Price level (mid) | 59.7% |
| 2 | Year | 9.2% |
| 3 | State | 8.1% |
| 4 | Variety | 5.9% |
| 5 | Grade | 5.4% |

**Key insight:** Location (state) and crop variety are the strongest real-world drivers of price after current market level.

---

## 🖥️ Demo — Kisan Mitra App

### Features
- Select crop, state, mandi, variety, grade
- Enter current min/max market price
- Choose prediction month
- Get predicted modal price instantly
- Market advisory: **HOLD / SELL / NEUTRAL**
- Feature importance chart
- Monthly price trend visualization

### Screenshots
*(Add your app screenshots here)*

---

## ⚙️ How to Run

### 1. Install dependencies
```bash
pip install streamlit xgboost scikit-learn pandas matplotlib
```

### 2. Make sure `cleaned_data.csv` is in the same folder

### 3. Run the app
```bash
streamlit run app.py
```

### 4. Open in browser
```
http://localhost:8501
```

---

## 📁 Project Structure

```
ML PROJECT/
├── cleaned_data.csv        # Cleaned dataset
├── app.py                  # Streamlit UI
├── model.py                # XGBoost training pipeline
├── eda.ipynb               # Exploratory Data Analysis
├── feature_importance.png  # Feature importance chart
└── README.md               # This file
```

---

## 🎯 Results

- **MAE of ₹77.79** — model is off by only ₹78 on average across thousands of price records
- **R² of 0.8975** — model explains ~90% of all price variation in the dataset
- **1,552 mandis** covered across India
- **Real-time advisory** helps farmers make data-driven sell/hold decisions

---

## 🔮 Future Scope

- Integrate live mandi prices via Agmarknet API
- Add weather data (rainfall, temperature) as features
- Expand to 50+ crops
- SMS-based advisory system for farmers without smartphones
- Multi-language support (Hindi, Marathi, Telugu)

---

## 📚 References

- [Agmarknet — National Horticulture Board](https://agmarknet.gov.in)
- [XGBoost Documentation](https://xgboost.readthedocs.io)
- [Streamlit Documentation](https://docs.streamlit.io)
- Dataset: Kaggle Indian Agricultural Market Prices