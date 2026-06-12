import cv2
import joblib
import numpy as np
import pandas as pd
import os

from skimage.feature import graycomatrix, graycoprops

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load("random_forest_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ==========================
# LOAD NAMA KOLOM
# ==========================

columns = pd.read_csv(
    "glcm_features.csv"
).drop("Label", axis=1).columns

# ==========================
# INPUT GAMBAR
# ==========================

image_path = input("Masukkan path gambar: ").strip()

print("\nMengecek file...")

if not os.path.exists(image_path):
    print("❌ File tidak ditemukan!")
    exit()

print("✅ File ditemukan")

# ==========================
# BACA GAMBAR
# ==========================

img = cv2.imread(
    image_path,
    cv2.IMREAD_GRAYSCALE
)

if img is None:
    print("❌ Gagal membaca gambar!")
    exit()

# ==========================
# PREPROCESSING
# ==========================

img = cv2.resize(
    img,
    (256, 256)
)

# ==========================
# EKSTRAKSI GLCM
# ==========================

glcm = graycomatrix(
    img,
    distances=[1],
    angles=[
        0,
        np.pi/4,
        np.pi/2,
        3*np.pi/4
    ],
    levels=256,
    symmetric=True,
    normed=True
)

contrast = graycoprops(
    glcm,
    'contrast'
)[0]

correlation = graycoprops(
    glcm,
    'correlation'
)[0]

energy = graycoprops(
    glcm,
    'energy'
)[0]

homogeneity = graycoprops(
    glcm,
    'homogeneity'
)[0]

dissimilarity = graycoprops(
    glcm,
    'dissimilarity'
)[0]

asm = graycoprops(
    glcm,
    'ASM'
)[0]

# ==========================
# SUSUN FITUR
# ==========================

features = []

features.extend(contrast)
features.extend(correlation)
features.extend(energy)
features.extend(homogeneity)
features.extend(dissimilarity)
features.extend(asm)

# ==========================
# DATAFRAME
# ==========================

X = pd.DataFrame(
    [features],
    columns=columns
)

# ==========================
# PREDIKSI
# ==========================

prediction = model.predict(X)[0]

label = label_encoder.inverse_transform(
    [prediction]
)[0]

# ==========================
# CONFIDENCE
# ==========================

probability = model.predict_proba(X)

confidence = np.max(probability) * 100

# ==========================
# OUTPUT
# ==========================

print("\n" + "="*40)
print("HASIL PREDIKSI")
print("="*40)

print("Jenis Daun :", label)
print(f"Confidence : {confidence:.2f}%")

print("="*40)