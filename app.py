import streamlit as st
import joblib
import numpy as np
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="AI Car Evaluator")

# ================= STYLE =================
st.markdown("""
<style>
html, body, .stApp {
    background: linear-gradient(135deg, #000000, #0c0c0c, #002200);
    color: white;
}

.block-container {
    padding: 2rem 4rem;
}

.stButton>button {
    background: linear-gradient(90deg, #00ff99, #00cc66);
    border-radius: 10px;
    border: none;
    color: black;
    font-weight: bold;
    padding: 0.6rem 2rem;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD =================
model = joblib.load("svm_car_model.pkl")
scaler = joblib.load("scaler.pkl")
encoders = joblib.load("encoders.pkl")
features = joblib.load("feature_names.pkl")

# ================= HEADER =================
st.title("🚗 AI Car Acceptability Evaluator")
st.caption("Support Vector Machine Classification System")

# ================= INPUT SECTION =================
st.subheader("Car Specifications")

inputs = {}
col1, col2, col3 = st.columns(3)

with col1:
    inputs["buying"] = st.selectbox("Buying Price", encoders["buying"].classes_)
    inputs["maint"] = st.selectbox("Maintenance Cost", encoders["maint"].classes_)

with col2:
    inputs["doors"] = st.selectbox("Number of Doors", encoders["doors"].classes_)
    inputs["persons"] = st.selectbox("Passenger Capacity", encoders["persons"].classes_)

with col3:
    inputs["lug_boot"] = st.selectbox("Luggage Boot Size", encoders["lug_boot"].classes_)
    inputs["safety"] = st.selectbox("Safety Rating", encoders["safety"].classes_)

# ================= PREDICTION =================
if st.button("Run Evaluation"):

    encoded_values = [
        encoders["buying"].transform([inputs["buying"]])[0],
        encoders["maint"].transform([inputs["maint"]])[0],
        encoders["doors"].transform([inputs["doors"]])[0],
        encoders["persons"].transform([inputs["persons"]])[0],
        encoders["lug_boot"].transform([inputs["lug_boot"]])[0],
        encoders["safety"].transform([inputs["safety"]])[0],
    ]

    input_array = np.array(encoded_values).reshape(1, -1)
    input_scaled = scaler.transform(input_array)

    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]

    predicted_class = encoders["class"].inverse_transform([prediction])[0]
    confidence = max(probabilities) * 100

    st.subheader("Evaluation Result")

    colA, colB = st.columns([1, 1])

    # ===== CONFIDENCE GAUGE =====
    with colA:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=confidence,
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#00ff99"}
            }
        ))

        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font={"color": "white"}
        )

        st.plotly_chart(fig, use_container_width=True)

    # ===== INTERPRETATION =====
    with colB:

        if predicted_class == "unacc":
            st.error("This car is classified as Unacceptable.")
            explanation = "Based on pricing, safety, and specifications, this configuration is not recommended."

        elif predicted_class == "acc":
            st.warning("This car is Acceptable.")
            explanation = "The car meets minimum standards but may lack strong safety or value advantages."

        elif predicted_class == "good":
            st.success("This car is rated Good.")
            explanation = "The vehicle offers solid value, reasonable cost, and good safety standards."

        else:
            st.success("This car is rated Very Good.")
            explanation = "This configuration provides excellent safety, affordability, and passenger capacity."

        st.write(
            f"The model is **{confidence:.2f}% confident** in this classification."
        )
        st.write(explanation)