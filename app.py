import gc
import os
import time
import random
from math import gcd
from functools import reduce
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(
    page_title="Benchmark FPB Euclidean: Iteratif vs Rekursif",
    page_icon="🌦️",
    layout="wide",
)

# ==========================================
# KONFIGURASI DEFAULT BENCHMARK
# ==========================================
MIN_STASIUN = 2
MAX_STASIUN = 100_000
DEFAULT_TITIK_GRAFIK = 15  # Jumlah titik sampel pada rentang 1 s/d n
DEFAULT_ULANG = 3          # Pengulangan dalam 1 timer agar waktu terbaca akurat (ms)
DEFAULT_RUNS = 5           # Ambil waktu tercepat (min) dari 5 run untuk membuang noise OS

LANGKAH_STASIUN = {"A": 2, "B": 3, "C": 4, "D": 6, "E": 9, "F": 12, "G": 24}


# ==========================================
# 1. ALGORITMA EUCLIDEAN (ITERATIF & REKURSIF)
# ==========================================
def gcd_iteratif(a: int, b: int) -> int:
    while b != 0:
        sisa = a % b
        a = b
        b = sisa
    return a


def gcd_rekursif(a: int, b: int) -> int:
    if b == 0:
        return a
    return gcd_rekursif(b, a % b)


def fpb_banyak_iteratif(arr: list[int]) -> int:
    hasil = arr[0]
    for i in range(1, len(arr)):
        hasil = gcd_iteratif(hasil, arr[i])
    return hasil


def fpb_banyak_rekursif(arr: list[int]) -> int:
    hasil = arr[0]
    for i in range(1, len(arr)):
        hasil = gcd_rekursif(hasil, arr[i])
    return hasil


# ==========================================
# 2. BACA DATASET DARI REPO GITHUB & CACHE
# ==========================================
@st.cache_data(show_spinner="Memuat dataset cuaca dari repository...")
def load_stasiun_dari_csv() -> tuple[pd.DataFrame, str]:
    """Membaca weather_timestamps.csv atau weatherHistory.csv dari repo GitHub."""
    kandidat_file = ["weather_timestamps.csv", "weatherHistory.csv"]
    file_ditemukan = next((f for f in kandidat_file if os.path.exists(f)), None)

    if file_ditemukan is not None:
        df = pd.read_csv(file_ditemukan, usecols=["Formatted Date"])
        df["waktu"] = pd.to_datetime(df["Formatted Date"], utc=True)
        df = df.drop_duplicates("waktu").sort_values("waktu").reset_index(drop=True)

        baris = []
        for nama, jam in LANGKAH_STASIUN.items():
            detik = int(df.iloc[::jam]["waktu"].diff().dropna().dt.total_seconds().mode()[0])
            baris.append({
                "Stasiun": f"Stasiun {nama}",
                "Kode": nama,
                "Frekuensi (jam)": jam,
                "Interval (detik)": detik,
            })
        status = f"Dataset lokal `{file_ditemukan}` berhasil dimuat ({len(df):,} baris waktu unik)."
        return pd.DataFrame(baris), status

    fallback = pd.DataFrame([
        {
            "Stasiun": f"Stasiun {nama}",
            "Kode": nama,
            "Frekuensi (jam)": jam,
            "Interval (detik)": jam * 3600,
        }
        for nama, jam in LANGKAH_STASIUN.items()
    ])
    status = "Menggunakan tabel interval default hasil ekstraksi Kaggle Weather Dataset."
    return fallback, status


@st.cache_data
def generate_pool_stasiun(interval_kaggle: list[int]) -> list[int]:
    """Membuat 100.000 data interval stasiun secara deterministik (seed=42) di memori web."""
    rng = random.Random(42)
    return [rng.choice(interval_kaggle) for _ in range(MAX_STASIUN)]


# ==========================================
# 3. FUNGSI BENCHMARK (CPU TIME + MIN RUN)
# ==========================================
def buat_titik_uji(n: int, jumlah_titik: int = DEFAULT_TITIK_GRAFIK) -> list[int]:
    """Menentukan titik pengukuran berurutan dari data ke-1 hingga data ke-n."""
    if n <= jumlah_titik:
        return list(range(1, n + 1))
    titik = np.linspace(1, n, jumlah_titik, dtype=int).tolist()
    return sorted(set(titik))


def ukur_waktu(func,
