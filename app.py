import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

st.title("🏦 Loan Approval Prediction App")

# Dataset
data = {
    'Income': [25000, 30000, 40000, 50000, 60000, 70000, 80000, 90000, 100000, 120000],
    'Credit_Score': [500, 550, 600, 650, 700, 720, 750, 780, 800, 850],
    'Loan_Amount': [100000, 150000, 200000, 250000, 300000, 350000, 400000, 450000, 500000, 550000],
    'Loan_Approved': [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
}

df = pd.DataFrame(data)

X = df[['Income', 'Credit_Score', 'Loan_Amount']]
y = df['Loan_Approved']

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

st.subheader("Enter Applicant Details")

income = st.number_input("Income", min_value=0)
credit_score = st.number_input("Credit Score", min_value=300, max_value=900)
loan_amount = st.number_input("Loan Amount", min_value=0)

if st.button("Predict Loan Approval"):

    input_data = pd.DataFrame({
        'Income': [income],
        'Credit_Score': [credit_score],
        'Loan_Amount': [loan_amount]
    })

    prediction = model.predict(input_data)

    # Show prediction
    if prediction[0] == 1:
        st.success("✅ Loan Approved")

        st.write("### Reason:")
        if credit_score >= 650:
            st.write("- Good Credit Score")
        if income >= 50000:
            st.write("- Sufficient Income")
        if loan_amount <= income * 5:
            st.write("- Loan amount is manageable")

    else:
        st.error("❌ Loan Not Approved")

        st.write("### Reason:")
        if credit_score < 650:
            st.write("- Low Credit Score")
        if income < 50000:
            st.write("- Low Income")
        if loan_amount > income * 5:
            st.write("- Loan amount too high compared to income")

   