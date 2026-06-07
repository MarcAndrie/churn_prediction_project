import streamlit as st
import pandas as pd
import joblib

# 1. Load the AI Model we saved in Phase 3
model = joblib.load('xgboost_churn_model.pkl')

# 2. Load the column structure so the AI knows what to expect
# We take the first row of our training data, multiply it by 0 so it's completely blank!
template = pd.read_csv('X_train_ready.csv').head(1) * 0

# --- THE UI (User Interface) ---
st.title("🛡️ Customer Retention CRM")
st.markdown("Enter a customer's profile below to predict if they will cancel their subscription.")

col1, col2 = st.columns(2)
with col1:
    tenure = st.slider("Tenure (Months with company)", 0, 72, 12)
    monthly_charges = st.number_input("Monthly Bill ($)", value=50.0)
with col2:
    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    total_charges = tenure * monthly_charges # Simple estimation

# --- THE LOGIC ---
if st.button("Predict Churn Risk"):
    # Fill our blank template with the user's inputs
    template['tenure'] = tenure
    template['MonthlyCharges'] = monthly_charges
    template['TotalCharges'] = total_charges
    
    # Handle the Contract One-Hot Encoding
    if contract == "One year":
        template['Contract_One year'] = 1
    elif contract == "Two year":
        template['Contract_Two year'] = 1
    # If it's month-to-month, both stay 0!

    # 3. Make the Prediction
    # First, load our "currency converter"
    scaler = joblib.load('my_scaler.pkl')
    
    # Second, convert the user's raw numbers into tiny robot numbers!
    cols_to_scale = ['tenure', 'MonthlyCharges', 'TotalCharges']
    template[cols_to_scale] = scaler.transform(template[cols_to_scale])
    
    # Finally, ask the AI to predict using the converted numbers!
    probability = model.predict_proba(template)[0][1]
    
    st.divider()
    if probability > 0.50:
        st.error(f"🚨 HIGH RISK: This customer has a {probability * 100:.1f}% chance of churning!")
        st.markdown("**Recommendation:** Offer them a discount to switch to a 1-year contract immediately.")
    else:
        st.success(f"✅ SAFE: This customer only has a {probability * 100:.1f}% chance of churning.")