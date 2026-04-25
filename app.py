import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==============================
# LOAD MODELS
# ==============================

rf_model = joblib.load("rf_model.pkl")   # save separately
dt_model = joblib.load("dt_model.pkl")

st.title("⚡ Energy Consumption Prediction")

st.write("Enter the details below:")

# ==============================
# USER INPUTS
# ==============================

T2M = st.number_input("Temperature (T2M)", value=25.0)
RH2M = st.number_input("Humidity (RH2M)", value=60.0)
PRECTOT = st.number_input("Precipitation", value=0.0)

HDD18_3 = st.number_input("Heating Degree Days", value=0.0)
CDD0 = st.number_input("Cooling Degree Days (CDD0)", value=0.0)
CDD10 = st.number_input("Cooling Degree Days (CDD10)", value=0.0)

hour = st.slider("Hour of Day", 0, 23, 12)
month = st.slider("Month", 1, 12, 6)

T2M_MAX = st.number_input("Max Temperature", value=30.0)
T2M_MIN = st.number_input("Min Temperature", value=20.0)

prev_energy = st.number_input("Previous Hour Energy", value=40.0)

building = st.selectbox("Select Building", ["A", "B"])


# ==============================
# PREDICTION BUTTON
# ==============================

if st.button("Predict"):

    # Base DataFrame
    input_df = pd.DataFrame([{
        'T2M': T2M,
        'RH2M': RH2M,
        'PRECTOT': PRECTOT,
        'HDD18_3': HDD18_3,
        'CDD0': CDD0,
        'CDD10': CDD10,
        'hour': hour,
        'month': month,
        'T2M_MAX': T2M_MAX,
        'T2M_MIN': T2M_MIN
    }])

    # ==============================
    # FEATURE ENGINEERING
    # ==============================

    input_df['dayofweek'] = 2
    input_df['is_weekend'] = 0

    input_df['temp_range'] = input_df['T2M_MAX'] - input_df['T2M_MIN']

    input_df['lag_1'] = prev_energy
    input_df['rolling_mean_3'] = prev_energy

    input_df['Building_ID_B'] = 1 if building == "B" else 0

    # ==============================
    # FINAL FEATURE ORDER
    # ==============================

    final_columns = [
        'T2M',
        'RH2M',
        'PRECTOT',
        'HDD18_3',
        'CDD0',
        'CDD10',
        'hour',
        'dayofweek',
        'month',
        'is_weekend',
        'temp_range',
        'lag_1',
        'rolling_mean_3',
        'Building_ID_B'
    ]

    input_df = input_df[final_columns]

    # ==============================
    # PREDICTIONS
    # ==============================

    rf_pred = rf_model.predict(input_df)[0]
    dt_pred = dt_model.predict(input_df)[0]

    # ==============================
    # DISPLAY RESULTS
    # ==============================

    st.subheader("🔮 Predictions")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Random Forest Prediction", round(rf_pred, 2))

    with col2:
        st.metric("Decision Tree Prediction", round(dt_pred, 2))

    # ==============================
    # COMPARISON TABLE
    # ==============================

    st.subheader("📊 Model Comparison")

    # You can hardcode or load from file
    comparison_df = pd.DataFrame({
        'Model': ['Random Forest', 'Decision Tree'],
        'MAE': [3.06, 3.49],
        'R2 Score': [0.9787, 0.9709]
    })

    st.dataframe(comparison_df)

    # ==============================
    # BEST MODEL HIGHLIGHT
    # ==============================

    st.success("✅ Random Forest performs better due to higher accuracy and stability")