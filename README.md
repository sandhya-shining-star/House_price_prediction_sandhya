# 🏠 House Price Prediction Web App

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

> 🎓 **Internship Week 1 Project — XYlofy AI**  
> Built by **Sandhya**

---

## 📌 Project Overview

Real estate buyers and sellers often rely on guesswork to estimate a property's
fair value. This project builds a **Machine Learning web app** that predicts
house prices based on property features like size, number of rooms, location,
and amenities — and identifies which features most strongly influence price.

---

## 🚀 Live Demo

 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/61f7baf1-b9a4-4422-98b7-c9b2056b7561" />
 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/08b014f0-08a5-4fde-abdb-dfbad4d44249" />
 <img width="1366" height="768" alt="image" src="https://github.com/user-attachments/assets/0f55e2f4-f76e-4486-91bf-6526f8bffea6" />




---

## 📁 Project Structure

```
HousePricePrediction_Sandhya/
│
├── app.py                  ← Streamlit web app
├── analysis.ipynb          ← Jupyter Notebook (all 5 tasks)
├── Housing.csv             ← Dataset (Kaggle)
├── summary.docx            ← 1-page project summary
├── requirements.txt        ← Python dependencies
├── README.md               ← You are here!
│
└── charts/
    ├── chart1_price_distribution.png
    ├── chart2_correlation_heatmap.png
    └── chart3_actual_vs_predicted.png
```

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| Source | [Kaggle — Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) |
| Rows | 545 |
| Columns | 13 |
| Target | `price` |
| Features | area, bedrooms, bathrooms, stories, mainroad, guestroom, basement, hotwaterheating, airconditioning, parking, prefarea, furnishingstatus |

---

## ✅ Tasks Completed

### Task 1 — Data Loading & Exploration
- Loaded CSV using Pandas
- Displayed first 10 rows
- Identified target (`price`) and 12 feature columns
- Confirmed zero missing values across all columns

### Task 2 — Data Cleaning
- Checked and removed duplicate rows (none found)
- Converted 6 binary `yes/no` columns → `1/0` numeric encoding
- Applied one-hot encoding to `furnishingstatus` (3 → 2 dummy columns)
- Final cleaned shape: `545 rows × 14 columns`

### Task 3 — Model Building

| Metric | Linear Regression | Random Forest |
|--------|:-----------------:|:-------------:|
| MAE | ₹9,70,043 | ₹10,22,560 |
| RMSE | ₹13,24,507 | ₹14,01,497 |
| R² Score | **0.6329 ✅** | 0.6114 |

🏆 **Winner: Linear Regression**

### Task 4 — Visualizations
- 📊 Chart 1: Price Distribution Histogram
- 🔥 Chart 2: Feature Correlation Heatmap
- 🎯 Chart 3: Actual vs Predicted Scatter Plot

### Task 5 — Insights & Summary
- **Top features:** Area, Bathrooms, Air Conditioning, Preferred Area
- **Model accuracy:** Linear Regression explains ~63% of price variation
- **Surprising finding:** Hot water heating had minimal price impact
- **Business tip:** Prioritize area size and AC when pricing premium listings

---

## 🔮 App Features

- 🎛️ **Interactive sidebar** — adjust all house features with sliders & dropdowns
- 🔮 **Predict button** — get instant price prediction on click
- 📊 **Data Overview tab** — explore the full dataset and statistics
- 📈 **Visualizations tab** — all 3 charts rendered live
- 🤖 **Model Results tab** — compare Linear Regression vs Random Forest
- 📋 **Input Summary** — see all your inputs in a clean table
- 📊 **Prediction bar chart** — visual comparison of both model predictions

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Main programming language |
| Pandas | Data loading and cleaning |
| NumPy | Numerical operations |
| Scikit-learn | ML models and evaluation |
| Matplotlib | Charts and plots |
| Seaborn | Correlation heatmap |
| Streamlit | Web app deployment |
| Jupyter Notebook | Analysis and exploration |

---

## ⚙️ How to Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/house-price-prediction.git
cd house-price-prediction
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the Streamlit app**
```bash
streamlit run app.py
```

**4. Open in browser**
```
http://localhost:8501
```

---

## 🧪 Test Values to Try

| Test | Area | Beds | AC | Pref Area | Expected Price |
|------|------|------|----|-----------|---------------|
| 🏚️ Budget | 2,000 | 2 | No | No | ~₹20–30 Lakhs |
| 🏠 Mid Range | 5,000 | 3 | No | No | ~₹50–60 Lakhs |
| 🏡 Family | 8,000 | 4 | Yes | No | ~₹70–80 Lakhs |
| 🏘️ Premium | 11,000 | 4 | Yes | Yes | ~₹90L–1Cr |
| 🏰 Luxury | 15,000 | 6 | Yes | Yes | ~₹1.2–1.3 Crore |

---

## 📈 Key Insights

- 🏠 **Area (sq ft)** is the single strongest predictor of house price
- ❄️ **Air conditioning** significantly increases property value
- ⭐ **Preferred area location** adds a strong price premium
- 🚿 **Bathrooms** matter more than bedrooms for pricing
- 🔥 **Hot water heating** had surprisingly low impact on price

---
 

---

## 🙏 Acknowledgements

- Dataset: [Kaggle — Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
- Internship: [XYlofy AI](https://www.xylofyai.com)

---

⭐ **If you found this useful, please star the repo!**
