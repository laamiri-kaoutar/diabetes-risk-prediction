import streamlit as st
import joblib
import numpy as np
import math

model = joblib.load("./models/final_model.pkl")
scaler = joblib.load("./models/scaler.pkl")

st.title("Prédiction du Risque de Diabète")

st.write(
    "Entrez les données cliniques du patient. "
    "Les valeurs doivent être positives (aucun zéro n’est autorisé pour l’Insuline et le DPF car la transformation logarithmique est utilisée)."
)

glucose = st.number_input("Glucose", min_value=0.0, step=0.1, value=110.0)
age = st.number_input("Âge", min_value=0.0, step=1.0, value=35.0)
blood_pressure = st.number_input("Pression artérielle", min_value=0.0, step=0.1, value=70.0)
skin_thickness = st.number_input("Épaisseur du pli cutané", min_value=0.0, step=0.1, value=25.0)
bmi = st.number_input("Indice de Masse Corporelle (BMI)", min_value=0.0, step=0.1, value=28.0)

insulin = st.number_input("Insuline", min_value=0.0001, step=0.1, value=80.0)
dpf = st.number_input("Fonction de prédisposition génétique au diabète (DPF)", min_value=0.0001, step=0.001, value=0.5)

if st.button("Prédire le risque"):
    try:
        insulin_log = math.log(insulin)
        dpf_log = math.log(dpf)

        X_new = np.array([[glucose, age, blood_pressure, skin_thickness, bmi, insulin_log, dpf_log]])

        X_new_scaled = scaler.transform(X_new)

        prediction = model.predict(X_new_scaled)[0]

        if prediction == 1:
            st.success(" Risque FAIBLE de diabète")
        else:
            st.error(" Risque ÉLEVÉ de diabète")

    except Exception as e:
        st.error(f"Erreur lors de la prédiction : {e}")
