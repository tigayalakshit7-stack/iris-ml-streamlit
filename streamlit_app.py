import joblib 
import numpy as np 
import streamlit as st

st.set_page_config(page_title="Iris ML Predictor", layout="centered") 

st.title("Iris Flower Predictor (Beginner ML Project)") 
st.write("Trained locally using 3 models and auto-selected best model.")

# Load model 
@st.cache_data 
def load_bundle():
    return joblib.load("model/iris_best_model.pkl")

bundle = load_bundle() 
model = bundle["model"] 
names = bundle["target_names"] 
feature_names = bundle["feature_names"]

st.subheader(" Input Features")

# Sliders (beginner friendly) 
sepal_len = st.slider(feature_names[0], 4.0, 8.0, 5.1) 
sepal_wid = st.slider(feature_names[1], 2.0, 4.5, 3.5) 
petal_len = st.slider(feature_names[2], 1.0, 7.0, 1.4) 
petal_wid = st.slider(feature_names[3], 0.1, 2.5, 0.2)

x = np.array([[sepal_len, sepal_wid, petal_len, petal_wid]], dtype=float)

if st.button(" Predict"):
    pred = model.predict(x)[0] 
    st.success(f"Predicted Flower: **{names[pred]}**") 
    st.info(f"Model used: **{bundle['model_name']}**")
