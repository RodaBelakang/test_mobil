import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
	page_title = "Belajar Klasifikasi Mobil",
	page_icon = ":red_car:"
)

model = joblib.load("model_klasifikasi_mobil.joblib")

st.title(":red_car: Belajar Klasifikasi Mobil")
st.markdown("Aplikasi machine learning classification untuk memprediksi kualitas mobil")

brand = st.pills("Asal Daerah", ["Toyota", "Honda", "Suzuki", "Mitsubishi"], default="Toyota")
horsepower = st.slider("Horsepower", 70, 250, 155)
top_speed_kmh = st.slider("Top Speed KMH", 120, 300, 180)

if st.button("Prediksi", type="primary"):
	data_baru = pd.DataFrame([[brand,horsepower,top_speed_kmh]], columns=["brand", "horsepower", "top_speed_kmh"])
	prediksi = model.predict(data_baru)[0]
	presentase = max(model.predict_proba(data_baru)[0])
	st.success(f"Model memprediksi **{prediksi}** dengan tingkat keyakinan **{presentase*100:.2f}%**")

st.divider()
st.caption("Dibuat oleh **Mbewe** :red_car:")