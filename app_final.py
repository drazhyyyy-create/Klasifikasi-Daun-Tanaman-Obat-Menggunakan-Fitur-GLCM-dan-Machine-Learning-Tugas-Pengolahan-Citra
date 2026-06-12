import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib
import os

from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Medicinal Leaf Classification System",
    page_icon="🍃",
    layout="wide"

)

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load("random_forest_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ==================================================
# LEAF INFORMATION
# ==================================================

leaf_info = {

    "Alpinia Galanga (Lengkuas)":
    {
        "indo":"Lengkuas",
        "manfaat":[
            "Mengatasi peradangan",
            "Menjaga kesehatan pencernaan",
            "Sebagai antioksidan alami"
        ]
    },

    "Amaranthus Viridis (Bayam Hijau)":
    {
        "indo":"Bayam Hijau",
        "manfaat":[
            "Sumber zat besi",
            "Menjaga kesehatan mata",
            "Meningkatkan daya tahan tubuh"
        ]
    },

    "Artocarpus Heterophyllus (Nangka)":
    {
        "indo":"Nangka",
        "manfaat":[
            "Melancarkan pencernaan",
            "Menjaga kesehatan jantung",
            "Sumber antioksidan"
        ]
    },

    "Azadirachta Indica (Mimba)":
    {
        "indo":"Mimba",
        "manfaat":[
            "Antibakteri alami",
            "Menjaga kesehatan kulit",
            "Meningkatkan imun tubuh"
        ]
    },

    "Citrus Limon (Lemon)":
    {
        "indo":"Lemon",
        "manfaat":[
            "Sumber vitamin C",
            "Meningkatkan daya tahan tubuh",
            "Membantu detoksifikasi"
        ]
    },

    "Ficus Auriculata (Ara Daun Lebar)":
    {
        "indo":"Ara Daun Lebar",
        "manfaat":[
            "Menjaga kesehatan pencernaan",
            "Mengandung antioksidan",
            "Membantu metabolisme tubuh"
        ]
    },

    "Jasminum (Melati)":
    {
        "indo":"Melati",
        "manfaat":[
            "Efek relaksasi",
            "Mengurangi stres",
            "Menjaga kesehatan kulit"
        ]
    },

    "Mangifera Indica (Mangga)":
    {
        "indo":"Mangga",
        "manfaat":[
            "Antioksidan tinggi",
            "Menjaga kesehatan pencernaan",
            "Membantu mengontrol gula darah"
        ]
    },

    "Mentha (Mint)":
    {
        "indo":"Mint",
        "manfaat":[
            "Menyegarkan pernapasan",
            "Meredakan gangguan pencernaan",
            "Memberikan efek relaksasi"
        ]
    },

    "Moringa Oleifera (Kelor)":
    {
        "indo":"Kelor",
        "manfaat":[
            "Kaya nutrisi",
            "Meningkatkan daya tahan tubuh",
            "Sebagai antioksidan"
        ]
    },

    "Murraya Koenigii (Daun Kari)":
    {
        "indo":"Daun Kari",
        "manfaat":[
            "Menjaga kesehatan pencernaan",
            "Mengontrol kadar gula darah",
            "Antioksidan alami"
        ]
    },

    "Ocimum Tenuiflorum (Kemangi Suci)":
    {
        "indo":"Kemangi Suci",
        "manfaat":[
            "Meningkatkan imun",
            "Mengurangi stres",
            "Menjaga kesehatan jantung"
        ]
    },

    "Psidium Guajava (Guava)":
    {
        "indo":"Jambu Biji",
        "manfaat":[
            "Kaya vitamin C",
            "Meningkatkan daya tahan tubuh",
            "Menjaga kesehatan pencernaan"
        ]
    },

    "Punica Granatum (Delima)":
    {
        "indo":"Delima",
        "manfaat":[
            "Antioksidan tinggi",
            "Menjaga kesehatan jantung",
            "Mengurangi peradangan"
        ]
    },

    "Santalum Album (Cendana)":
    {
        "indo":"Cendana",
        "manfaat":[
            "Aromaterapi alami",
            "Efek menenangkan",
            "Menjaga kesehatan kulit"
        ]
    }
}

# ==================================================
# CSS PREMIUM
# ==================================================

st.markdown("""
<style>

.big-title{
font-size:40px;
font-weight:800;
color:white;
}

.sub-title{
font-size:18px;
color:#BDBDBD;
}

.metric-card{
background:#1E293B;
padding:15px;
border-radius:15px;
text-align:center;
}

.metric-number{
font-size:28px;
font-weight:bold;
color:#4ADE80;
}

.metric-text{
color:white;
}

.result-card{
background:#122B1F;
padding:25px;
border-radius:15px;
border:1px solid #1F8A70;
}

.footer{
text-align:center;
color:gray;
padding-top:20px;
padding-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.markdown("""
<div class='big-title'>
🍃 Medicinal Leaf Classification System
</div>

<div class='sub-title'>
Identifikasi 15 Jenis Daun Tanaman Obat Menggunakan
GLCM Texture Feature Extraction dan Random Forest Classification
</div>

<hr>
""", unsafe_allow_html=True)

# ==================================================
# TOP METRICS
# ==================================================

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.metric("Dataset","1016")

with c2:
    st.metric("Classes","15")

with c3:
    st.metric("GLCM Features","24")

with c4:
    st.metric("Accuracy","79.9%")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("📚 Tentang Sistem")

st.sidebar.success("Model berhasil dimuat")

st.sidebar.markdown("### 📊 Informasi Dataset")

st.sidebar.write("Jumlah Data : 1016")
st.sidebar.write("Jumlah Kelas : 15")
st.sidebar.write("Metode : GLCM")
st.sidebar.write("Classifier : Random Forest")
st.sidebar.write("Jumlah Fitur : 24")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🎯 Evaluasi Model")

st.sidebar.write("Accuracy : 79.90%")
st.sidebar.write("Precision : 82.03%")
st.sidebar.write("Recall : 79.90%")
st.sidebar.write("F1 Score : 78.51%")

st.sidebar.markdown("---")

st.sidebar.markdown("### 🌿 Daftar Kelas")

for kelas in label_encoder.classes_:
    st.sidebar.write("✓", kelas)

# ==================================================
# FEATURE EXTRACTION
# ==================================================

def extract_glcm_features(image):

    image = cv2.resize(image, (256,256))

    glcm = graycomatrix(
        image,
        distances=[1],
        angles=[0,np.pi/4,np.pi/2,3*np.pi/4],
        levels=256,
        symmetric=True,
        normed=True
    )

    features = []

    for prop in [
        "contrast",
        "correlation",
        "energy",
        "homogeneity",
        "dissimilarity",
        "ASM"
    ]:

        values = graycoprops(glcm, prop)[0]
        features.extend(values)

    return np.array(features)

# ==================================================
# UPLOAD
# ==================================================

uploaded_file = st.file_uploader(
    "📤 Upload Gambar Daun",
    type=["jpg","jpeg","png"]
)

# ==================================================
# PREDICTION
# ==================================================

if uploaded_file:

    image = Image.open(uploaded_file)

    col1,col2 = st.columns([1.2,1])

    with col1:

        st.image(
            image,
            caption="Gambar Input",
            use_container_width=True
        )

    img = np.array(image.convert("L"))

    features = extract_glcm_features(img)

    feature_names = [

        'Contrast_0','Contrast_45','Contrast_90','Contrast_135',
        'Correlation_0','Correlation_45','Correlation_90','Correlation_135',
        'Energy_0','Energy_45','Energy_90','Energy_135',
        'Homogeneity_0','Homogeneity_45','Homogeneity_90','Homogeneity_135',
        'Dissimilarity_0','Dissimilarity_45','Dissimilarity_90','Dissimilarity_135',
        'ASM_0','ASM_45','ASM_90','ASM_135'
    ]

    features_df = pd.DataFrame(
        [features],
        columns=feature_names
    )

    prediction_encoded = model.predict(features_df)[0]

    probabilities = model.predict_proba(features_df)[0]

    prediction_label = label_encoder.inverse_transform(
        [prediction_encoded]
    )[0]

    confidence = np.max(probabilities) * 100

    class_labels = label_encoder.inverse_transform(
        model.classes_
    )

    result_df = pd.DataFrame({
        "Jenis Daun": class_labels,
        "Probabilitas (%)": probabilities * 100
    })

    result_df = result_df.sort_values(
        by="Probabilitas (%)",
        ascending=False
    )

    # ==========================================
    # INTERPRETASI
    # ==========================================

    if confidence >= 90:
        interpretasi = "Sangat Tinggi"
    elif confidence >= 75:
        interpretasi = "Tinggi"
    elif confidence >= 60:
        interpretasi = "Sedang"
    else:
        interpretasi = "Rendah"

    with col2:

        st.success("Prediksi Berhasil")

        st.markdown(f"""
        <div class='result-card'>
        <h2>{prediction_label}</h2>
        <h3>Confidence</h3>
        <h1>{confidence:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(confidence/100))

        st.info(
            f"Tingkat keyakinan model: {interpretasi}"
        )

    # ==========================================
    # INFORMASI DAUN
    # ==========================================

    info = leaf_info[prediction_label]

    st.markdown("## 🌿 Hasil Identifikasi")

    st.write(
        f"**Nama Indonesia :** {info['indo']}"
    )

    st.write(
        f"**Nama Ilmiah :** {prediction_label}"
    )

    st.write(
        f"**Confidence :** {confidence:.2f}%"
    )

    st.markdown("---")

    tabs = st.tabs([
        "🏆 Top Prediction",
        "📊 Probability Chart",
        "🧠 GLCM Features",
        "🌿 Informasi Daun",
        "📈 Evaluasi Model"
    ])

    # ==========================================
    # TAB 1
    # ==========================================

    with tabs[0]:

        st.subheader("Top 3 Prediksi")

        top3 = result_df.head(3).copy()

        top3.insert(
            0,
            "Ranking",
            [1,2,3]
        )

        st.dataframe(
            top3,
            use_container_width=True
        )

        st.caption(
            "Probabilitas menunjukkan tingkat keyakinan model terhadap masing-masing kelas daun."
        )

    # ==========================================
    # TAB 2
    # ==========================================

    with tabs[1]:

        st.subheader("Distribusi Probabilitas")

        chart_df = result_df.head(10)

        st.bar_chart(
            chart_df.set_index(
                "Jenis Daun"
            )
        )

        st.info(
            "Grafik menunjukkan distribusi probabilitas hasil klasifikasi terhadap seluruh kelas daun. Kelas dengan probabilitas tertinggi dipilih sebagai hasil prediksi akhir."
        )

    # ==========================================
    # TAB 3
    # ==========================================

    with tabs[2]:

        glcm_df = pd.DataFrame({
            "Feature": feature_names,
            "Value": features
        })

        st.dataframe(
            glcm_df,
            use_container_width=True
        )

    # ==========================================
    # TAB 4
    # ==========================================

    with tabs[3]:

        st.subheader(info["indo"])

        st.write(
            f"**Nama Ilmiah:** {prediction_label}"
        )

        st.markdown(
            "### Manfaat"
        )

        for manfaat in info["manfaat"]:
            st.write("✅", manfaat)

    # ==========================================
    # TAB 5
    # ==========================================

    with tabs[4]:

        st.subheader("Evaluasi Model")

        if os.path.exists(
            "accuracy_comparison.png"
        ):
            st.image(
                "accuracy_comparison.png",
                caption="Perbandingan Akurasi Model"
            )

        if os.path.exists(
            "confusion_matrix.png"
        ):
            st.image(
                "confusion_matrix.png",
                caption="Confusion Matrix"
            )

        if os.path.exists(
            "feature_importance.png"
        ):
            st.image(
                "feature_importance.png",
                caption="Feature Importance"
            )

# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<hr>

<div class='footer'>

<b>Program Studi Ilmu Komputer</b><br>
Universitas Pakuan Bogor<br><br>

Mata Kuliah Pengolahan Citra<br><br>

GLCM Texture Feature Extraction<br>
Random Forest Classification<br><br>

Medicinal Leaf Classification System © 2026

</div>
""", unsafe_allow_html=True)