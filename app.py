import streamlit as st
import cv2
import numpy as np
import pandas as pd
import joblib

from PIL import Image
from skimage.feature import graycomatrix, graycoprops

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Medicinal Leaf Classification",
    page_icon="🍃",
    layout="wide"
)

# ==================================================
# LOAD MODEL
# ==================================================

model = joblib.load("random_forest_model.pkl")

# ==================================================
# CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

.big-title {
    font-size: 50px;
    font-weight: 800;
    color: white;
}

.sub-title {
    font-size: 24px;
    color: #B0B0B0;
}

.result-card {
    background: #122B1F;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #1F8A70;
}

.metric-card {
    background: #1E293B;
    padding: 15px;
    border-radius: 15px;
    text-align: center;
}

.metric-number {
    font-size: 32px;
    font-weight: bold;
    color: #4ADE80;
}

.metric-text {
    font-size: 16px;
    color: white;
}

.footer {
    text-align:center;
    color:gray;
    margin-top:40px;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# HEADER
# ==================================================

st.markdown(
"""
<div class='big-title'>
🍃 Medicinal Leaf Classification System
</div>

<div class='sub-title'>
Identifikasi 15 Jenis Daun Tanaman Obat Menggunakan
GLCM Texture Feature Extraction dan Random Forest
</div>

<hr>
""",
unsafe_allow_html=True
)

# ==================================================
# TOP CARDS
# ==================================================

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class='metric-card'>
    <div class='metric-number'>1016</div>
    <div class='metric-text'>Dataset</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='metric-card'>
    <div class='metric-number'>15</div>
    <div class='metric-text'>Classes</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='metric-card'>
    <div class='metric-number'>24</div>
    <div class='metric-text'>GLCM Features</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class='metric-card'>
    <div class='metric-number'>79.9%</div>
    <div class='metric-text'>Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("📚 Tentang Sistem")

st.sidebar.info("""
Dataset : 1016 gambar

Jumlah Kelas : 15

Metode : GLCM

Classifier : Random Forest

Fitur : 24
""")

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
        'contrast',
        'correlation',
        'energy',
        'homogeneity',
        'dissimilarity',
        'ASM'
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

if uploaded_file:

    image = Image.open(uploaded_file)

    col1, col2 = st.columns([1.2,1])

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

    prediction = model.predict(features_df)[0]

    probabilities = model.predict_proba(features_df)[0]

    confidence = np.max(probabilities)*100

    classes = model.classes_

    result_df = pd.DataFrame({
        "Class":classes,
        "Probability":probabilities
    })

    result_df = result_df.sort_values(
        by="Probability",
        ascending=False
    )

    with col2:

        st.success("Prediksi Berhasil")

        st.markdown(f"""
        <div class='result-card'>
        <h2>{prediction}</h2>
        <h1>{confidence:.2f}%</h1>
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(confidence/100))

    st.write("")
    st.write("")

    tab1, tab2, tab3 = st.tabs([
        "🏆 Top Prediction",
        "📊 Probability Chart",
        "🔬 GLCM Features"
    ])

    # ==================================
    # TAB 1
    # ==================================

    with tab1:

        st.subheader("Top 3 Prediction")

        st.dataframe(
            result_df.head(3),
            use_container_width=True
        )

    # ==================================
    # TAB 2
    # ==================================

    with tab2:

        chart_df = result_df.head(10)

        st.bar_chart(
            chart_df.set_index("Class")
        )

    # ==================================
    # TAB 3
    # ==================================

    with tab3:

        glcm_df = pd.DataFrame({
            "Feature":feature_names,
            "Value":features
        })

        st.dataframe(
            glcm_df,
            use_container_width=True
        )

# ==================================================
# FOOTER
# ==================================================

st.markdown("""
<hr>

<div class='footer'>

Pengolahan Citra Digital <br>
Metode GLCM + Random Forest <br><br>

Medicinal Leaf Classification System 2026

</div>
""", unsafe_allow_html=True)