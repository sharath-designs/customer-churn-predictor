import streamlit as st
import pandas as pd
import joblib
import os

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="Telco Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# BASE DIRECTORY
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# LOAD MODEL FILES
# ==========================================
@st.cache_resource
def load_assets():
    try:
        scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
        model = joblib.load(os.path.join(BASE_DIR, "random.pkl"))
        columns = joblib.load(os.path.join(BASE_DIR, "columns.pkl"))

        return scaler, model, columns

    except FileNotFoundError as e:
        st.error(f"❌ Missing file: {e}")
        return None, None, None


# Load assets
scaler, model, columns = load_assets()

# ==========================================
# TITLE
# ==========================================
st.title("📊 Telco Customer Churn Predictor")

st.write(
    "Enter customer information below to predict "
    "whether the customer is likely to churn."
)

st.markdown("---")

# ==========================================
# INPUT UI
# ==========================================
col1, col2 = st.columns(2)

with col1:

    st.subheader("👤 Customer Details")

    age = st.slider(
        "Age",
        min_value=18,
        max_value=100,
        value=35
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

    married = st.selectbox(
        "Married",
        ["No", "Yes"]
    )

    dependents = st.number_input(
        "Number of Dependents",
        min_value=0,
        max_value=10,
        value=0
    )

with col2:

    st.subheader("💰 Financial Details")

    extra_data_charges = st.number_input(
        "Total Extra Data Charges ($)",
        min_value=0.0,
        value=0.0
    )

    long_distance_charges = st.number_input(
        "Total Long Distance Charges ($)",
        min_value=0.0,
        value=25.0
    )

    total_revenue = st.number_input(
        "Total Revenue ($)",
        min_value=0.0,
        value=150.0
    )

    satisfaction = st.slider(
        "Satisfaction Score",
        min_value=1,
        max_value=5,
        value=4
    )

st.markdown("---")

# ==========================================
# PREDICT BUTTON
# ==========================================
if st.button("🚀 Predict Churn"):

    if scaler is not None and model is not None:

        # Convert categorical inputs
        senior_val = 1 if senior_citizen == "Yes" else 0
        married_val = 1 if married == "Yes" else 0

        # ==========================================
        # CREATE INPUT DATA
        # ==========================================
        input_dict = {
            'Age': age,
            'Senior Citizen': senior_val,
            'Married': married_val,
            'Number of Dependents': dependents,
            'Total Extra Data Charges': extra_data_charges,
            'Total Long Distance Charges': long_distance_charges,
            'Total Revenue': total_revenue,
            'Satisfaction Score': satisfaction
        }

        # Convert to dataframe
        input_data = pd.DataFrame([input_dict])

        # Match training columns exactly
        input_data = input_data.reindex(
            columns=columns,
            fill_value=0
        )

        try:
            # ==========================================
            # SCALE DATA
            # ==========================================
            scaled_data = scaler.transform(input_data)

            # ==========================================
            # MAKE PREDICTIONS
            # ==========================================
            prediction = model.predict(scaled_data)[0]

            probability = model.predict_proba(
                scaled_data
            )[0][1]

            # ==========================================
            # DISPLAY RESULTS
            # ==========================================
            st.subheader("🔮 Prediction Result")

            if prediction == 1:

                st.error(
                    f"⚠️ HIGH CHURN RISK\n\n"
                    f"Customer has a "
                    f"{probability * 100:.2f}% chance of leaving."
                )

            else:

                st.success(
                    f"✅ LOYAL CUSTOMER\n\n"
                    f"Customer has a "
                    f"{(1 - probability) * 100:.2f}% chance of staying."
                )

            # Probability bar
            st.progress(float(probability))

            # ==========================================
            # SHOW INPUT SUMMARY
            # ==========================================
            with st.expander("📋 Customer Input Summary"):

                st.dataframe(input_data)

        except Exception as e:

            st.error(f"❌ Prediction Error: {e}")

    else:

        st.warning(
            "⚠️ Model or scaler not loaded properly."
        )