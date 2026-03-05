# ==========================================
# MISI PRAKTIKUM - DATA PREPROCESSING
# Tahap 1: Eksplorasi
# Tahap 2: Cleaning
# Tahap 3: Normalisasi
# Tahap 4: Visualisasi
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ==========================================
# TAHAP 1: EKSPLORASI
# ==========================================

print("=== MEMBACA DATASET ===")
df = pd.read_csv("titanic.csv")  # pastikan file ada

print("\n=== 5 DATA TERATAS ===")
print(df.head())

print("\n=== INFO DATA ===")
print(df.info())

print("\n=== DESKRIPSI STATISTIK ===")
print(df.describe())

print("\n=== JUMLAH MISSING VALUES ===")
print(df.isnull().sum())

# ==========================================
# TAHAP 2: CLEANING
# ==========================================

print("\n=== PROSES CLEANING ===")

# 1️⃣ Mengisi Missing Value pada Age dengan MEDIAN
# Alasan:
# Median lebih tahan terhadap outlier dibanding mean
# Cocok untuk data yang distribusinya skewed
df['Age'].fillna(df['Age'].median(), inplace=True)

# 1️⃣ Tambahan: Mengisi Missing Value pada Fare dengan MEDIAN
# Karena Fare juga memiliki missing value
df['Fare'].fillna(df['Fare'].median(), inplace=True)

# 2️⃣ Mengisi Missing Value pada Embarked dengan MODUS
# Karena ini data kategorikal
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# 3️⃣ Drop kolom Cabin (karena terlalu banyak missing value)
if 'Cabin' in df.columns:
    df.drop(columns=['Cabin'], inplace=True)

print("\n=== MISSING VALUES SETELAH CLEANING ===")
print(df.isnull().sum())

# ==========================================
# 4️⃣ Menghapus Outlier menggunakan IQR (pada Fare)
# ==========================================

Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df = df[(df['Fare'] >= lower_bound) & (df['Fare'] <= upper_bound)]

print("\n=== DATA SETELAH HAPUS OUTLIER ===")
print(df.shape)

# ==========================================
# TAHAP 3: NORMALISASI
# ==========================================

print("\n=== PROSES NORMALISASI ===")

# 1️⃣ MinMaxScaler untuk Age
minmax_scaler = MinMaxScaler()
df['Age_MinMax'] = minmax_scaler.fit_transform(df[['Age']])

# 2️⃣ StandardScaler (Z-Score) untuk Fare
standard_scaler = StandardScaler()
df['Fare_Zscore'] = standard_scaler.fit_transform(df[['Fare']])

print("\n=== HASIL NORMALISASI (5 DATA TERATAS) ===")
print(df[['Age', 'Age_MinMax', 'Fare', 'Fare_Zscore']].head())

# ==========================================
# TAHAP 4: VISUALISASI
# ==========================================

# Histogram Age sebelum dan sesudah normalisasi
plt.figure()
plt.hist(df['Age'], bins=20)
plt.title("Distribusi Age (Original)")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

plt.figure()
plt.hist(df['Age_MinMax'], bins=20)
plt.title("Distribusi Age (MinMax Scaled)")
plt.xlabel("Age_MinMax")
plt.ylabel("Frequency")
plt.show()

# Boxplot Fare setelah hapus outlier
plt.figure()
plt.boxplot(df['Fare'])
plt.title("Boxplot Fare (Tanpa Outlier)")
plt.show()

# Heatmap korelasi
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Heatmap Korelasi")
plt.show()

# ==========================================
# SIMPAN DATA HASIL PREPROCESSING
# ==========================================

df.to_csv("titanic_cleaned.csv", index=False)

print("\n=== SELESAI ===")
print("File hasil preprocessing disimpan sebagai: titanic_cleaned.csv")