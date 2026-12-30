import os
import requests
import streamlit as st

# API URL
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

# Page settings
st.set_page_config(
    page_title="Sleep Quality Prediction",
    page_icon="🌙",
    layout="centered"
)

# Title
st.title("🌙 Sleep Quality Prediction")
st.write("Machine Learning Based Sleep Quality Prediction System")

st.divider()

# Input details
st.subheader("Enter Your Details")

stress = st.slider("Stress Level", 1, 10, 5)

phone = st.number_input(
    "Phone Usage Before Sleep (minutes)",
    min_value=0, max_value=600, value=60
)

screen = st.number_input(
    "Daily Screen Time (hours)",
    min_value=0.0, max_value=24.0, value=5.0
)

sleep = st.number_input(
    "Sleep Duration (hours)",
    min_value=0.0, max_value=24.0, value=7.0
)

notifications = st.number_input(
    "Notifications Received Per Day",
    min_value=0, max_value=2000, value=100
)

activity = st.number_input(
    "Physical Activity (minutes)",
    min_value=0, max_value=1440, value=30
)

st.divider()

# Prediction button
if st.button("🔮 Predict Sleep Quality", use_container_width=True):

    data = {
        "stress_level": float(stress),
        "phone_usage_before_sleep_minutes": int(phone),
        "daily_screen_time_hours": float(screen),
        "sleep_duration_hours": float(sleep),
        "notifications_received_per_day": int(notifications),
        "physical_activity_minutes": int(activity)
    }

    try:
        response = requests.post(
            f"{API_URL}/predict",
            json=data,
            timeout=30
        )

        response.raise_for_status()

        result = response.json()

        st.success("Prediction Completed Successfully!")

        st.metric(
            "Predicted Sleep Quality Score",
            result["predicted_sleep_quality_score"]
        )

    except requests.RequestException as e:
        st.error(f"API Error: {e}")