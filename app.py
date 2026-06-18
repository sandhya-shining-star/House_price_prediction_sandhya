import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# ── Title ─────────────────────────────────────────────────
st.title("🏠 House Price Prediction App")
st.markdown("**Internship Week 1 Project — XYlofy AI** | Built by Sandhya")
st.markdown("---")

# ── Load & Train Models ───────────────────────────────────
@st.cache_data
def load_and_train():
    df = pd.read_csv("Housing.csv")
    binary_cols = ['mainroad','guestroom','basement',
                   'hotwaterheating','airconditioning','prefarea']
    for col in binary_cols:
        df[col] = df[col].map({'yes': 1, 'no': 0})
    df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)

    X = df.drop('price', axis=1)
    y = df['price']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    lr = LinearRegression()
    lr.fit(X_train, y_train)

    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    return df, X, y, X_train, X_test, y_train, y_test, lr, rf

df, X, y, X_train, X_test, y_train, y_test, lr, rf = load_and_train()

# ── Sidebar — Input Features ──────────────────────────────
st.sidebar.header("🔮 Predict House Price")
st.sidebar.markdown("Fill in the details and click **Predict**!")
st.sidebar.markdown("---")

area            = st.sidebar.slider("📐 Area (sq ft)", 1000, 16000, 5000, 100)
bedrooms        = st.sidebar.selectbox("🛏️ Bedrooms", [1, 2, 3, 4, 5, 6])
bathrooms       = st.sidebar.selectbox("🚿 Bathrooms", [1, 2, 3, 4])
stories         = st.sidebar.selectbox("🏢 Stories (floors)", [1, 2, 3, 4])
parking         = st.sidebar.selectbox("🚗 Parking Spaces", [0, 1, 2, 3])
mainroad        = st.sidebar.radio("🛣️ Main Road?", ["Yes", "No"])
guestroom       = st.sidebar.radio("🛋️ Guest Room?", ["Yes", "No"])
basement        = st.sidebar.radio("🏚️ Basement?", ["Yes", "No"])
hotwaterheating = st.sidebar.radio("🔥 Hot Water Heating?", ["Yes", "No"])
airconditioning = st.sidebar.radio("❄️ Air Conditioning?", ["Yes", "No"])
prefarea        = st.sidebar.radio("⭐ Preferred Area?", ["Yes", "No"])
furnishing      = st.sidebar.selectbox("🛋️ Furnishing Status",
                                       ["furnished", "semi-furnished", "unfurnished"])

st.sidebar.markdown("---")

# ── Predict Button ────────────────────────────────────────
predict_clicked = st.sidebar.button("🔮 PREDICT PRICE", use_container_width=True)

# ── Main Area — 4 Tabs ────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🔮 Prediction Result",
    "📊 Data Overview",
    "📈 Visualizations",
    "🤖 Model Results"
])

# ── Tab 1: Prediction Result ──────────────────────────────
with tab1:
    st.markdown("### 🔮 House Price Prediction")

    if predict_clicked:
        def encode(val): return 1 if val == "Yes" else 0

        input_data = pd.DataFrame([{
            'area': area,
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'stories': stories,
            'mainroad': encode(mainroad),
            'guestroom': encode(guestroom),
            'basement': encode(basement),
            'hotwaterheating': encode(hotwaterheating),
            'airconditioning': encode(airconditioning),
            'parking': parking,
            'prefarea': encode(prefarea),
            'furnishingstatus_semi-furnished': 1 if furnishing == "semi-furnished" else 0,
            'furnishingstatus_unfurnished':   1 if furnishing == "unfurnished" else 0,
        }])

        pred_lr = lr.predict(input_data)[0]
        pred_rf = rf.predict(input_data)[0]
        avg     = (pred_lr + pred_rf) / 2

        # ── Result Cards ──────────────────────────────────
        st.success("✅ Prediction Complete!")
        st.markdown("---")

        col1, col2, col3 = st.columns(3)
        col1.metric("📉 Linear Regression",  f"₹{pred_lr:,.0f}")
        col2.metric("🌲 Random Forest",       f"₹{pred_rf:,.0f}")
        col3.metric("💰 Average Estimate",    f"₹{avg:,.0f}", delta="Best Estimate")

        st.markdown("---")

        # ── Input Summary ─────────────────────────────────
        st.markdown("#### 📋 Your Input Summary")
        summary = pd.DataFrame({
            'Feature': ['Area (sq ft)', 'Bedrooms', 'Bathrooms', 'Stories',
                        'Parking', 'Main Road', 'Guest Room', 'Basement',
                        'Hot Water Heating', 'Air Conditioning',
                        'Preferred Area', 'Furnishing'],
            'Value': [area, bedrooms, bathrooms, stories, parking,
                      mainroad, guestroom, basement, hotwaterheating,
                      airconditioning, prefarea, furnishing]
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)

        # ── Price Bar Chart ───────────────────────────────
        st.markdown("#### 📊 Prediction Comparison")
        fig, ax = plt.subplots(figsize=(6, 3))
        models = ['Linear Regression', 'Random Forest', 'Average']
        prices = [pred_lr, pred_rf, avg]
        colors = ['#4C72B0', '#55A868', '#DD8452']
        bars = ax.bar(models, [p/1e6 for p in prices], color=colors,
                      edgecolor='white', width=0.5)
        for bar, val in zip(bars, prices):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 0.02,
                    f'₹{val/1e6:.2f}M',
                    ha='center', fontsize=10, fontweight='bold')
        ax.set_ylabel('Price (Millions ₹)')
        ax.set_title('Predicted Price by Model')
        ax.set_ylim(0, max(prices)/1e6 * 1.3)
        st.pyplot(fig)

    else:
        # ── Placeholder before clicking ───────────────────
        st.info("👈 Fill in the house details in the sidebar and click **🔮 PREDICT PRICE** to see the result!")
        st.image("https://via.placeholder.com/700x300?text=Fill+details+%E2%86%90+then+click+Predict",
                 use_column_width=True)

# ── Tab 2: Data Overview ──────────────────────────────────
with tab2:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Houses",  f"{df.shape[0]}")
    col2.metric("Features",      f"{df.shape[1]-1}")
    col3.metric("Avg Price",     f"₹{df['price'].mean()/1e6:.2f}M")
    col4.metric("Max Price",     f"₹{df['price'].max()/1e6:.2f}M")

    st.markdown("### 📋 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.markdown("### 📐 Basic Statistics")
    st.dataframe(df.describe(), use_container_width=True)

# ── Tab 3: Visualizations ─────────────────────────────────
with tab3:
    st.markdown("### Chart 1 — Price Distribution")
    fig1, ax1 = plt.subplots(figsize=(10, 4))
    ax1.hist(df['price']/1e6, bins=30, color='steelblue', edgecolor='white')
    ax1.axvline(df['price'].mean()/1e6, color='red', linestyle='--',
                label=f"Mean: ₹{df['price'].mean()/1e6:.2f}M")
    ax1.set_xlabel("Price (Millions ₹)")
    ax1.set_ylabel("Count")
    ax1.set_title("Distribution of House Prices")
    ax1.legend()
    st.pyplot(fig1)

    st.markdown("### Chart 2 — Correlation Heatmap")
    fig2, ax2 = plt.subplots(figsize=(10, 7))
    cols = ['price','area','bedrooms','bathrooms','stories',
            'parking','mainroad','airconditioning','prefarea']
    cols = [c for c in cols if c in df.columns]
    sns.heatmap(df[cols].corr(), annot=True, fmt='.2f',
                cmap='RdYlGn', center=0, ax=ax2,
                linewidths=0.5, linecolor='white')
    ax2.set_title("Feature Correlation Heatmap")
    plt.xticks(rotation=45, ha='right')
    st.pyplot(fig2)

    st.markdown("### Chart 3 — Actual vs Predicted")
    y_pred_lr = lr.predict(X_test)
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.scatter(y_test/1e6, y_pred_lr/1e6, alpha=0.6,
                color='steelblue', edgecolors='white')
    lims = [y_test.min()/1e6, y_test.max()/1e6]
    ax3.plot(lims, lims, 'r--', linewidth=2, label='Perfect Prediction')
    ax3.set_xlabel("Actual Price (Millions ₹)")
    ax3.set_ylabel("Predicted Price (Millions ₹)")
    ax3.set_title("Actual vs Predicted — Linear Regression")
    ax3.legend()
    st.pyplot(fig3)

# ── Tab 4: Model Results ──────────────────────────────────
with tab4:
    y_pred_lr = lr.predict(X_test)
    y_pred_rf = rf.predict(X_test)

    mae_lr  = mean_absolute_error(y_test, y_pred_lr)
    rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    r2_lr   = r2_score(y_test, y_pred_lr)
    mae_rf  = mean_absolute_error(y_test, y_pred_rf)
    rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    r2_rf   = r2_score(y_test, y_pred_rf)

    st.markdown("### 🤖 Model Comparison")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📉 Linear Regression")
        st.metric("R² Score", f"{r2_lr:.4f}")
        st.metric("MAE",      f"₹{mae_lr:,.0f}")
        st.metric("RMSE",     f"₹{rmse_lr:,.0f}")
    with col2:
        st.markdown("#### 🌲 Random Forest")
        st.metric("R² Score", f"{r2_rf:.4f}")
        st.metric("MAE",      f"₹{mae_rf:,.0f}")
        st.metric("RMSE",     f"₹{rmse_rf:,.0f}")

    winner = "Linear Regression" if r2_lr > r2_rf else "Random Forest"
    st.success(f"🏆 Best Model: **{winner}**")

    st.markdown("### 🔑 Feature Importance (Random Forest)")
    feat_imp = pd.Series(rf.feature_importances_,
                         index=X.columns).sort_values(ascending=True)
    fig4, ax4 = plt.subplots(figsize=(8, 5))
    feat_imp.plot(kind='barh', ax=ax4, color='steelblue')
    ax4.set_title("Feature Importance")
    ax4.set_xlabel("Importance Score")
    st.pyplot(fig4)

st.markdown("---")
st.markdown("Built with ❤️ by **Sandhya** | XYlofy AI Internship Week 1")