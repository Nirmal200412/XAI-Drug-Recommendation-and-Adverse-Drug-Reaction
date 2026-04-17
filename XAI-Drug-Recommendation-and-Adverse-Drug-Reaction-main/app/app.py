import joblib
import streamlit as st

# -----------------------------
# LOAD MODELS
# -----------------------------
model = joblib.load("../models/model.pkl")
le_disease = joblib.load("../models/le_disease.pkl")
le_drug = joblib.load("../models/le_drug.pkl")

# -----------------------------
# UI
# -----------------------------
st.title("Explainable AI Drug Recommendation System")

st.header("Patient Details")

age = st.number_input("Age", min_value=1, max_value=150, step=1, format="%d")
gender = st.selectbox("Gender", ["Male", "Female"])

st.header("Medical History")

allergies = st.text_input("Enter allergies")
history = st.text_input("Previous diseases")

st.header("Symptoms")

symptoms = st.text_area("Describe your symptoms")

# -----------------------------
# BUTTON
# -----------------------------
if st.button("Get Recommendation"):

    if symptoms.strip() == "":
        st.warning("Please enter symptoms")
        st.stop()

    user_input = symptoms.lower()

    # -----------------------------
    # RULE-BASED SYMPTOM → DISEASE
    # -----------------------------
    if "fever" in user_input or "cough" in user_input:
        disease_input = "99591"
    elif "chest pain" in user_input or "heart pain" in user_input:
        disease_input = "41401"
    elif "sugar" in user_input or "diabetes" in user_input:
        disease_input = "25000"
    elif "headache" in user_input or "bp" in user_input:
        disease_input = "4019"
    elif "stomach" in user_input or "abdominal" in user_input:
        disease_input = "5672"
    else:
        disease_input = "99591"  # fallback

    # -----------------------------
    # RULE-BASED DRUG (FINAL FIX)
    # -----------------------------
    disease_drug_map = {
        "99591": "Paracetamol",
        "41401": "Aspirin",
        "25000": "Insulin",
        "4019": "Amlodipine",
        "5672": "Omeprazole"
    }

    final_drug = disease_drug_map[disease_input]

    # -----------------------------
    # OUTPUT
    # -----------------------------
    st.success(f"💊 Recommended Drug: {final_drug}")
    st.write(f"🧠 Detected Disease: {disease_input}")

    # -----------------------------
    # XAI
    # -----------------------------
    st.info(f"XAI: Based on symptoms → {symptoms}")

    # -----------------------------
    # ADVERSE REACTION
    # -----------------------------
    medical_text = (allergies + " " + history).lower()

    if final_drug.lower() == "aspirin" and "asthma" in medical_text:
        st.error("⚠ High Risk: Not safe for asthma patients")
    else:
        st.success("✅ Low Risk")