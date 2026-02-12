import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

import streamlit as st
import pandas as pd
import joblib

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Fraud Detection System",
    layout="wide"
)

# ===============================
# LOAD MODEL & DATA
# ===============================
@st.cache_resource
def load_model():
    return joblib.load("fraud_model.pkl"), joblib.load("type_encoder.pkl")

@st.cache_data
def load_data():
    df = pd.read_csv("fraud.csv")
    df['month'] = (df['step'] // 30) + 1
    df['balance_diff_org'] = df['oldbalanceOrg'] - df['newbalanceOrig']
    df['balance_diff_dest'] = df['newbalanceDest'] - df['oldbalanceDest']
    return df

model, le = load_model()
df = load_data()

# ===============================
# SIDEBAR NAVIGATION (5 PAGES)
# ===============================
st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "",
    ["Predict Fraud", "Dashboard", "Analysis", "Data"]
)

# 🚨 PREDICT FRAUD
# =====================================================
if page == "Predict Fraud":
    st.title("Fraud Detection & Analytics System")

    col1, col2 = st.columns(2)

    with col1:
        step = st.number_input("Step", 0)
        txn_type = st.selectbox(
            "Transaction Type",
            ["PAYMENT","TRANSFER","CASH_OUT","DEBIT","CASH_IN"]
        )
        amount = st.number_input("Amount", 0.0)

    with col2:
        oldOrg = st.number_input("Old Balance (Sender)", 0.0)
        newOrg = st.number_input("New Balance (Sender)", 0.0)
        oldDest = st.number_input("Old Balance (Receiver)", 0.0)
        newDest = st.number_input("New Balance (Receiver)", 0.0)

    if st.button("Detect Fraud"):
        encoded = le.transform([txn_type])[0]
        X = pd.DataFrame([[step, encoded, amount,
                           oldOrg, newOrg, oldDest, newDest]],
            columns=[
                'step','type','amount',
                'oldbalanceOrg','newbalanceOrig',
                'oldbalanceDest','newbalanceDest'
            ])

        pred = model.predict(X)[0]
        prob = model.predict_proba(X)[0][1]

        if pred == 1:
            st.error(f"FRAUD DETECTED ({prob*100:.2f}%)")
        else:
            st.success(f"LEGIT TRANSACTION ({prob*100:.2f}%)")


elif page == "Dashboard":
    st.title("Dashboard Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Transactions", len(df))
    c2.metric("Total Fraud", df.isFraud.sum())
    c3.metric("Fraud Rate", f"{df.isFraud.mean()*100:.2f}%")
    c4.metric("Total Amount", f"{df.amount.sum():,.0f}")

    st.divider()

    st.subheader("Time Trends")
    st.line_chart(df.groupby('month').size())
    st.line_chart(df.groupby('month')['isFraud'].sum())

# =====================================================
# 🔍 ANALYSIS (TYPE + AMOUNT + BALANCE)
# =====================================================
elif page == "Analysis":
    st.title("Transaction Analysis")

    st.subheader("Transaction Types")
    st.bar_chart(df['type'].value_counts())
    st.bar_chart(df.groupby('type')['isFraud'].mean() * 100)

    st.subheader("Amount vs Balance")
    st.scatter_chart(df, x="amount", y="balance_diff_org")

    st.subheader("Balance Behavior")
    st.line_chart(df.groupby('month')['balance_diff_org'].mean())
    st.line_chart(df.groupby('month')['balance_diff_dest'].mean())


elif page == "About":
    st.title("ℹAbout This Application")

    st.markdown("""
    ### Fraud Detection & Analytics System

    This web application is designed to **detect fraudulent financial transactions**
    using **Machine Learning** and provide **interactive analytics dashboards**
    for deeper insights into transaction behavior.

    ---
    ### Machine Learning Model
    - **Algorithm:** XGBoost Classifier  
    - **Objective:** Binary classification (Fraud / Legitimate)  
    - **Output:** Fraud probability score  

    The model is trained on historical transaction data and optimized
    to handle **highly imbalanced datasets**, which are common in fraud detection.

    ---
    ###  Analytics Capabilities
    - Transaction volume trends
    - Fraud rate monitoring
    - Transaction type risk analysis
    - Amount & balance behavior insights

    ---
    ### Technology Stack
    - **Frontend:** Streamlit  
    - **Backend:** Python  
    - **ML Libraries:** XGBoost, Scikit-learn  
    - **Data Handling:** Pandas, NumPy  

    ---
    ### Use Cases
    - Banking & Financial Institutions  
    - Digital Wallets & Payment Gateways  
    - Academic & Research Projects  

    ---
    ### Developer Notes
    This project is built as a **scalable prototype** and can be extended with:
    - User authentication
    - Database integration (MySQL / PostgreSQL)
    - Real-time transaction monitoring
    - Model explainability (SHAP)

    ---
    *This application is intended for educational and demonstration purposes.*
    """)
