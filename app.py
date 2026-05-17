"""
Intelligent Loan Approval GUI Dashboard
Frontend & Backend integrated via Streamlit
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

# ==========================================
# 1. PAGE CONFIGURATION (FRONTEND SETUP)
# ==========================================
st.set_page_config(page_title="Loan Risk AI", page_icon="🏦", layout="centered") # Changed layout to centered for better vertical flow

# ==========================================
# 2. BACKEND MODEL ENGINE (CACHED FOR SPEED)
# ==========================================
@st.cache_resource
def load_and_train_model():
    """This acts as our backend server logic, training the model once on boot."""
    np.random.seed(42)
    n_samples = 5000
    df = pd.DataFrame({
        'Age': np.random.randint(21, 65, n_samples),
        'Income': np.random.randint(30000, 150000, n_samples),
        'LoanAmount': np.random.randint(5000, 50000, n_samples),
        'CreditScore': np.random.randint(300, 850, n_samples),
        'EmploymentType': np.random.choice(['Salaried', 'Self-Employed', 'Unemployed'], n_samples),
        'Education': np.random.choice(['High School', 'Bachelors', 'Masters', 'PhD'], n_samples),
        'YearsExperience': np.random.randint(0, 40, n_samples)
    })
    
    base_risk = (df['CreditScore'] / 850) * 0.5 + (df['Income'] / 150000) * 0.3 - (df['LoanAmount'] / 50000) * 0.2
    df['LoanApproved'] = (base_risk + np.random.normal(0, 0.1, n_samples) > 0.45).astype(int)

    X = df.drop('LoanApproved', axis=1)
    y = df['LoanApproved']

    num_features = ['Age', 'Income', 'LoanAmount', 'CreditScore', 'YearsExperience']
    cat_features = ['EmploymentType', 'Education']

    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_features),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_features)
    ])

    model = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42))
    ])
    
    model.fit(X, y)
    return model, X

# Boot up the backend
model, training_data = load_and_train_model()

# ==========================================
# 3. FRONTEND UI & INTERACTION
# ==========================================
st.markdown("### 🏦 Intelligent Loan Risk Assessment Framework")
st.markdown("*Enter the applicant's details below to generate an instant AI risk prediction.*")
st.divider()

st.subheader("Applicant Data Entry")

# Frontend Input Elements (Removed sidebar so they appear directly below)
age = st.slider("Age", 18, 80, 30)
income = st.number_input("Annual Income ($)", 10000, 300000, 65000)
loan_amt = st.number_input("Requested Loan Amount ($)", 1000, 100000, 20000)
credit_score = st.slider("Credit Score", 300, 850, 720)
emp_type = st.selectbox("Employment Type", ["Salaried", "Self-Employed", "Unemployed"])
edu = st.selectbox("Education Level", ["High School", "Bachelors", "Masters", "PhD"])
exp = st.slider("Years of Experience", 0, 40, 5)

st.write("") # Add a little vertical space

# Action Button to trigger the Backend
if st.button("Run AI Assessment", type="primary", use_container_width=True): # Made button full width for mobile
    
    # ==========================================
    # 4. FRONTEND-TO-BACKEND COMMUNICATION
    # ==========================================
    # Pack the frontend inputs into a format the backend understands (Pandas DataFrame)
    input_data = pd.DataFrame({
        'Age': [age], 'Income': [income], 'LoanAmount': [loan_amt],
        'CreditScore': [credit_score], 'EmploymentType': [emp_type],
        'Education': [edu], 'YearsExperience': [exp]
    })

    with st.spinner("Analyzing risk parameters..."):
        # Backend execution
        probability = model.predict_proba(input_data)[0][1]
        
        st.divider()
        st.subheader("📝 Assessment Results")
        
        # Display Probability Metrics
        st.metric(label="Approval Probability", value=f"{probability * 100:.1f}%")
        
        # Risk Tier Logic
        if probability >= 0.80:
            st.success("Low Risk - Auto Approve Candidate")
        elif probability >= 0.50:
            st.warning("Medium Risk - Manual Underwriting Required")
        else:
            st.error("High Risk - Auto Reject Candidate")
            
        st.divider()
        
        # Display Input Summary
        st.write("**Data Evaluated:**")
        st.dataframe(input_data, use_container_width=True)