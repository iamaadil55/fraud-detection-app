import joblib
import streamlit as st

# --- Load model ---
model = joblib.load("model.pkl")

st.set_page_config(page_title="Fraud Detection App", page_icon="🔍")
st.title("🔍 Fraud Detection App")
st.write("Enter the transaction details below to check its fraud risk.")

# --- Inputs ---
is_declined = st.selectbox("Transaction Declined?", ["Yes", "No"])
foreign_transaction = st.selectbox("Foreign Transaction?", ["Yes", "No"])
high_risk = st.selectbox("High Risk Country?", ["Yes", "No"])

avg_amount_days = st.number_input("Avg Amount (last N Days)", min_value=0.0)
transaction_amount = st.number_input("Transaction Amount", min_value=0.0)
number_declines_days = st.number_input("Number of Declines (last N Days)", min_value=0.0)
daily_chbk_avg_amt = st.number_input("Daily Chargeback Avg Amount", min_value=0.0)
six_m_avg = st.number_input("6-Month Avg Chargeback Amount", min_value=0.0)
six_m_freq = st.number_input("6-Month Chargeback Frequency", min_value=0.0)

# --- Build feature vector ---
# Order MUST match the training columns exactly (X = df.drop(columns=['is_fradulent','merchan_id'])):
# avg_amount_days, transaction_amount, is_declined, number_declines_days,
# foreign_transaction, high_risk_countries, daily_chbk_avg_amt, 6m_avg_chbk_amt, 6m_chbk_freq
input_data = [[
    avg_amount_days,
    transaction_amount,
    1 if is_declined == "Yes" else 0,
    number_declines_days,
    1 if foreign_transaction == "Yes" else 0,
    1 if high_risk == "Yes" else 0,
    daily_chbk_avg_amt,
    six_m_avg,
    six_m_freq,
]]

# --- Predict ---
if st.button("Predict"):
    # model.classes_ is ['fraudulent', 'non-fraudulent'] (alphabetical order),
    # so we look up the index instead of assuming column 1 = fraud.
    fraud_index = list(model.classes_).index("fraudulent")
    prob = model.predict_proba(input_data)[0][fraud_index]
    result = "⚠️ Fraud" if prob > 0.4 else "✅ Not Fraud"

    st.subheader(f"Prediction: {result}")
    st.write(f"Fraud Probability: {round(prob, 4)}")
