import streamlit as st
import numpy as np
import math
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from scipy.ndimage import median_filter

# Sahifa sozlamalari
st.set_page_config(page_title="Xenosignal Decoder Dashboard", layout="wide")

st.title("🛸 Advanced Alien Signal Parser & Noise Filter Dashboard")
st.markdown("Muallif: **Azamat Madrimov (FutureX)**. Ushbu tizim koinotdan kelgan shovqinli xom analog signallarni intellektual qayta ishlaydi.")

# ---------------------------------------------------------
# 1. ETALON 23x73 ARECIBO-LIKE PIKTOGRAMMA GENERATORI
# ---------------------------------------------------------
@st.cache_data
def generate_base_pattern():
    # 23x73 o'lchamli toza matritsa (Arecibo xabari mantiqi)
    matrix = np.zeros((23, 73), dtype=int)
    
    # Yon chegaralar (Ramka)
    matrix[2:21, 2] = 1
    matrix[2:21, 70] = 1
    
    # Inson figurasi (Markazda: 33-39 ustunlar, 8-18 qatorlar)
    matrix[7, 36] = 1  # Bosh
    matrix[8, 35:38] = 1
    matrix[9:13, 36] = 1  # Tana
    matrix[10, 33:40] = 1 # Qo'llar
    matrix[13:18, 35] = 1 # Oyoq 1
    matrix[13:18, 37] = 1 # Oyoq 2
    
    # DNK spiralsimon to'lqinlari (10-28 ustunlar)
    for r in range(4, 19):
        c1 = int(14 + 4 * np.sin(r * 0.8))
        c2 = int(22 + 4 * np.cos(r * 0.8))
        matrix[r, c1] = 1
        matrix[r, c2] = 1
        if r % 3 == 0:
            matrix[r, min(c1, c2):max(c1, c2) + 1] = 1
            
    # O'ng tomondagi "Koinot koordinatalari" yoki raqamli bloklar
    matrix[4:7, 45:65:2] = 1
    matrix[10:13, 46:66:3] = 1
    matrix[16:19, 44:60:2] = 1
    
    return matrix

base_matrix = generate_base_pattern()
flat_clean_signal = base_matrix.flatten() # 1679 bitli chiziqli massiv

# ---------------------------------------------------------
# SIDEBAR: PARAMETRLAR VA SHOVKIN SOZLAMALARI
# ---------------------------------------------------------
st.sidebar.header("🛠️ Signal & Shovqin Sozlamalari")

# Gaussian Noise
st.sidebar.subheader("1. Analog Shovqin (Gaussian)")
gauss_noise_std = st.sidebar.slider("Gaussian Noise (Sigma)", 0.0, 1.5, 0.4, 0.05)

# Salt-and-Pepper Noise
st.sidebar.subheader("2. Impulsli Shovqin (Salt & Pepper)")
sp_noise_prob = st.sidebar.slider("Salt & Pepper Ehtimolligi", 0.0, 0.3, 0.05, 0.01)

# Soft Factorization Tolerance
st.sidebar.subheader("3. Paket Yo'qolishi (Data Loss)")
bit_loss = st.sidebar.slider("Yo'qotilgan bitlar soni (Data Drop)", 0, 10, 3)
tolerance = st.sidebar.slider("Factorization Tolerance", 1, 15, 5)

# SciPy Median Filter
st.sidebar.subheader("4. Fazoviy Filtr (SciPy)")
median_kernel = st.sidebar.selectbox("Median Filter O'lchami (Kernel)", [1, 3, 5, 7], index=1)

# ---------------------------------------------------------
# 2. KOINOTDA SHOVKIN VA DATA LOSS SIMULYATSIYASI
# ---------------------------------------------------------
# Silliq signalni analog ko'rinishga keltiramiz (0->0.1, 1->0.9 ehtimol bilan)
analog_signal = np.where(flat_clean_signal == 1, 0.9, 0.1)

# Gaussian Oq shovqin qo'shish
gaussian_noise = np.random.normal(0, gauss_noise_std, size=analog_signal.shape)
noisy_signal = analog_signal + gaussian_noise

# Salt and Pepper (Impulsli raqamli shovqin) qo'shish
num_sp = int(sp_noise_prob * noisy_signal.size)
# Salt (kuchli impuls)
salt_idx = np.random.choice(noisy_signal.size, num_sp // 2, replace=False)
noisy_signal[salt_idx] = 2.5 # Yuqori amplituda pikseli
# Pepper (so'ngan impuls)
pepper_idx = np.random.choice(noisy_signal.size, num_sp // 2, replace=False)
noisy_signal[pepper_idx] = -1.5 # Past amplituda pikseli

# Data Drop simulyatsiyasi (Signal oxiridan bir nechta bit o'chib ketadi)
if bit_loss > 0:
    noisy_signal = noisy_signal[:-bit_loss]

# ---------------------------------------------------------
# 3. ADVANCED ALIEN SIGNAL PARSER LOGIKASI
# ---------------------------------------------------------
class StreamlitXenoParser:
    def __init__(self, raw_stream: np.ndarray):
        self.raw_stream = raw_stream.reshape(-1, 1)
        self.length = len(raw_stream)
        self.binary_bits = []
        
    def unsupervised_binarization(self):
        """KMeans orqali 0 va 1 klasterlarini aniqlash"""
        kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
        labels = kmeans.fit_predict(self.raw_stream)
        centers = kmeans.cluster_centers_.flatten()
        one_cluster_label = np.argmax(centers)
        self.binary_bits = np.where(labels == one_cluster_label, 1, 0)
        return self.binary_bits

    def soft_factorization(self, max_tolerance: int):
        """Yo'qotilgan bitlarni hisobga olib, eng yaqin 2D o'lchamlarni qidirish"""
        dimensions = []
        for offset in range(0, max_tolerance + 1):
            n = self.length + offset
            for i in range(2, int(math.sqrt(n)) + 1):
                if n % i == 0:
                    dimensions.append((i, n // i, offset))
        return dimensions

# Parserni ishga tushirish
parser = StreamlitXenoParser(noisy_signal)
binary_stream = parser.unsupervised_binarization()
dims = parser.soft_factorization(max_tolerance=tolerance)

# ---------------------------------------------------------
# 4. DASHBOARDDA VIZUALLASHTIRISH (MATPLOTLIB)
# ---------------------------------------------------------
st.subheader("📊 Signalni qayta ishlash bosqichlari")

# Eng to'g'ri o'lchamni (23x73) dinamik tanlash algoritmi
selected_dim = None
if dims:
    # Biz bilgan target o'lchamga eng yaqinini qidiramiz (yoki ro'yxatdagining birinchisini)
    for d in dims:
        if (d[0] == 23 and d[1] == 73) or (d[0] == 73 and d[1] == 23):
            selected_dim = d
            break
    if not selected_dim:
        selected_dim = dims[0] # Agar ideal o'lcham topilmasa, eng birinchi kombinatsiya

if selected_dim:
    rows, cols, pad = selected_dim
    st.info(f"🛰️ **Soft Factorization Natijasi:** Signal {rows}x{cols} matritsaga tekislash uchun tanlandi. (Kiritilgan padding: {pad} bit)")
    
    # 1. Shovqinli analog 2D ko'rinishi uchun tayyorlash
    # Vizualizatsiya uchun massivni xuddi shu o'lchamga keltiramiz
    padded_noisy = np.pad(noisy_signal, (0, pad), mode='constant', constant_values=0)
    matrix_noisy = padded_noisy.reshape(rows, cols)
    
    # 2. KMeans tiklagan binar tasvir
    padded_binary = np.pad(binary_stream, (0, pad), mode='constant', constant_values=0)
    matrix_binary = padded_binary.reshape(rows, cols)
    
    # 3. SciPy Median Filter yordamida tozalangan yakuniy tasvir
    if median_kernel > 1:
        matrix_clean = median_filter(matrix_binary, size=median_kernel)
    else:
        matrix_clean = matrix_binary

    # Matplotlib yordamida 3 ta grafikni yonma-yon chizish
    fig, axes = plt.subplots(1, 3, figsize=(20, 7))
    
    # Plot 1: Shovqinli analog xom signal
    sns.heatmap(matrix_noisy, ax=axes[0], cmap="inferno", cbar=False, xticklabels=False, yticklabels=False)
    axes[0].set_title("1. Noisy Analog Raw Signal\n(Gaussian + Salt-and-Pepper)", fontsize=14, color="white")
    
    # Plot 2: KMeans Binarized
    sns.heatmap(matrix_binary, ax=axes[1], cmap="binary", cbar=False, xticklabels=False, yticklabels=False)
    axes[1].set_title("2. KMeans Unsupervised Recovery\n(Soft Factorized Binary)", fontsize=14, color="white")
    
    # Plot 3: SciPy Median Filtered
    sns.heatmap(matrix_clean, ax=axes[2], cmap="matrix" if 'matrix' in plt.colormaps() else "YlGnBu_r", cbar=False, xticklabels=False, yticklabels=False)
    axes[2].set_title(f"3. SciPy 2D Median Filtered\n(Kernel Size: {median_kernel}x{median_kernel})", fontsize=14, color="white")
    
    # Grafik qora fon dizayni uchun (Kosmik atmosfera)
    fig.patch.set_facecolor('#0e1117')
    for ax in axes:
        ax.set_facecolor('#0e1117')
        
    st.pyplot(fig)
    
    # Metrikalar paneli
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Qabul qilingan xom signal uzunligi", f"{len(noisy_signal)} bit")
    with col2:
        st.metric("KMeans aniqlagan klasterlar", "2 (Signal / Shovqin)")
    with col3:
        # Ideal Arecibo xabari bilan o'xshashlik foizi (Accuracy)
        if matrix_clean.shape == base_matrix.shape:
            accuracy = np.mean(matrix_clean == base_matrix) * 100
            st.metric("Asl piktogrammaga moslik foizi (Accuracy)", f"{accuracy:.2f} %")
        else:
            st.metric("Asl piktogrammaga moslik foizi", "N/A (O'lcham mos kelmadi)")
            
else:
    st.error("Xatolik: Berilgan tolerance qiymatida signal uzunligini factorization qilib bo'lmadi. Sidebar orqali toleranceni oshiring!")
