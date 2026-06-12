import os
import cv2
import numpy as np
import pandas as pd

from tqdm import tqdm
from skimage.feature import graycomatrix, graycoprops

print("=== VERSI 24 FITUR BERJALAN ===")

# =========================
# PATH DATASET
# =========================

DATASET_PATH = "dataset"

# =========================
# PARAMETER GLCM
# =========================

distances = [1]

angles = [
    0,
    np.pi / 4,
    np.pi / 2,
    3 * np.pi / 4
]

# =========================
# MENYIMPAN HASIL
# =========================

data = []

# =========================
# LOOP SEMUA KELAS
# =========================

classes = sorted(os.listdir(DATASET_PATH))

for label in classes:

    class_folder = os.path.join(DATASET_PATH, label)

    image_files = os.listdir(class_folder)

    for image_name in tqdm(image_files, desc=label):

        image_path = os.path.join(class_folder, image_name)

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        # Resize
        img = cv2.resize(img, (256, 256))

        # GLCM
        glcm = graycomatrix(
            img,
            distances=distances,
            angles=angles,
            levels=256,
            symmetric=True,
            normed=True
        )

        # Ambil semua sudut (4 arah)
        contrast = graycoprops(glcm, 'contrast')[0]
        correlation = graycoprops(glcm, 'correlation')[0]
        energy = graycoprops(glcm, 'energy')[0]
        homogeneity = graycoprops(glcm, 'homogeneity')[0]
        dissimilarity = graycoprops(glcm, 'dissimilarity')[0]
        asm = graycoprops(glcm, 'ASM')[0]

        row = []

        row.extend(contrast)
        row.extend(correlation)
        row.extend(energy)
        row.extend(homogeneity)
        row.extend(dissimilarity)
        row.extend(asm)

        row.append(label)

        data.append(row)

# =========================
# CEK JUMLAH FITUR
# =========================

print("\nJumlah fitur per gambar:", len(data[0]))

# =========================
# NAMA KOLOM
# =========================

columns = [

    "Contrast_0",
    "Contrast_45",
    "Contrast_90",
    "Contrast_135",

    "Correlation_0",
    "Correlation_45",
    "Correlation_90",
    "Correlation_135",

    "Energy_0",
    "Energy_45",
    "Energy_90",
    "Energy_135",

    "Homogeneity_0",
    "Homogeneity_45",
    "Homogeneity_90",
    "Homogeneity_135",

    "Dissimilarity_0",
    "Dissimilarity_45",
    "Dissimilarity_90",
    "Dissimilarity_135",

    "ASM_0",
    "ASM_45",
    "ASM_90",
    "ASM_135",

    "Label"
]

# =========================
# DATAFRAME
# =========================

df = pd.DataFrame(data, columns=columns)

# =========================
# SAVE CSV
# =========================

df.to_csv("glcm_features.csv", index=False)

# =========================
# OUTPUT
# =========================

print("\nSelesai!")

print("\nShape Dataset:")
print(df.shape)

print("\nKolom Dataset:")
print(df.columns)

print("\n5 Data Pertama:")
print(df.head())

print("\nDaftar Label:")
print(df["Label"].unique())