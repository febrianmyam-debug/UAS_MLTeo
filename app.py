import json
import streamlit as st
from predict import predict_news
from src.config import *

# PAGE
st.set_page_config(
    page_title="IFA-SVM Chinese News Classification",
    page_icon="📰",
    layout="wide"
)

# LOAD METRICS
with open(METRICS_FILE, "r", encoding="utf-8") as f:
    metrics = json.load(f)

# SIDEBAR
with st.sidebar:
    st.title("CLASIFICATION MODEL")
    st.markdown(
        """
### Chinese News Classification

Metode yang digunakan:

- TF-IDF
- Information Gain
- Support Vector Machine
- Firefly Algorithm
- Improved Firefly Algorithm
"""
    )
    st.divider()
    
    model_name = st.selectbox(
        "Pilih Model",
        ("Standard SVM", "FA-SVM", "IFA-SVM")
    )
    st.divider()
    
    st.subheader("📈 Hasil Training")
    st.metric("Standard SVM", f"{metrics['Standard_SVM']*100:.2f}%")
    st.metric("FA-SVM", f"{metrics['FA_SVM']*100:.2f}%")
    st.metric("IFA-SVM", f"{metrics['IFA_SVM']*100:.2f}%")

# HEADER
st.title("📰 Chinese News Classification")
st.divider()

# INPUT
news = st.text_area(
    "Masukkan Berita China",
    height=250,
    placeholder="Tempelkan isi berita China di sini..."
)

predict_button = st.button("🔍 Prediksi", use_container_width=True)

# PREDICTION
if predict_button:
    if news.strip() == "":
        st.warning("Silakan masukkan berita terlebih dahulu.")
    else:
        with st.spinner("Melakukan prediksi..."):
            label, score = predict_news(news, model_name)
            
        st.success("Prediksi berhasil!")
        st.divider()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📂 Hasil Klasifikasi")
            st.success(label)

st.divider()
st.info(
    f"""
Model yang sedang digunakan :

**{model_name}**
"""
)