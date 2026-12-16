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
DEFAULT_ULANG = 5   # Pengulangan dalam 1 timer agar waktu terbaca akurat (ms)
DEFAULT_RUNS = 3    # Percobaan ulang untuk diambil nilai mediannya (stabilitas CPU)

LANGKAH_STASIUN = {"A": 2, "B": 3, "C": 4, "D": 6, "E": 9, "F": 12, "G": 24}

# Variasi interval sensor cuaca (detik) agar kedalaman rekursi Euclidean lebih panjang
POOL_VARIATIF = [
    420, 660, 780, 1020, 1140, 1380, 1620, 1860,
    2220, 2580, 3180, 4140, 5340, 6780, 10980, 17760,
]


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
    """Membaca weather_timestamps.csv atau weatherHistory.csv yang disimpan di repo GitHub."""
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
    status = (
        "File CSV belum ditemukan di repository — menggunakan tabel interval default "
        "hasil ekstraksi Kaggle Weather Dataset."
    )
    return fallback, status


@st.cache_data
def generate_pool_stasiun(mode: str, interval_kaggle: list[int]) -> list[int]:
    """Membuat 100.000 data interval stasiun secara deterministik (seed=42) di memori web."""
    rng = random.Random(42)
    pool = interval_kaggle if mode == "Kaggle Weather Dataset (Kelipatan Jam)" else POOL_VARIATIF
    return [rng.choice(pool) for _ in range(MAX_STASIUN)]


# ==========================================
# 3. FUNGSI BENCHMARK & SAMPLING DATA 1..N
# ==========================================
def buat_titik_uji(n: int, jumlah_titik: int) -> list[int]:
    """Menentukan titik pengukuran berurutan dari data ke-1 hingga data ke-n."""
    if n <= jumlah_titik:
        return list(range(1, n + 1))
    titik = np.linspace(1, n, jumlah_titik, dtype=int).tolist()
    return sorted(set(titik))


def ukur_waktu(func, data: list[int]) -> tuple[int, float]:
    """Mengukur waktu eksekusi (ms) dengan pengaturan default (ulang=5, median 3 run)."""
    hasil_waktu = []
    fpb_val = 0
    for _ in range(DEFAULT_RUNS):
        t0 = time.perf_counter()
        for _ in range(DEFAULT_ULANG):
            fpb_val = func(data)
        t1 = time.perf_counter()
        hasil_waktu.append((t1 - t0) * 1000.0)
    return fpb_val, float(np.median(hasil_waktu))


def format_durasi(detik: int) -> str:
    if detik % 3600 == 0:
        return f"{detik:,} detik ({detik // 3600} jam)"
    if detik % 60 == 0:
        return f"{detik:,} detik ({detik // 60} menit)"
    return f"{detik:,} detik"


# ==========================================
# 4. ANTARMUKA STREAMLIT
# ==========================================
st.title("🌦️ Perbandingan FPB Euclidean: Iteratif vs Rekursif")
st.markdown(
    "**Studi Kasus:** Menentukan interval pengamatan bersama dari beberapa stasiun cuaca "
    "yang mencatat data pada frekuensi berbeda *(BMKG / Kaggle Weather Dataset)*."
)

STASIUN_DASAR, status_csv = load_stasiun_dari_csv()
st.caption(f"📁 Sumber data: {status_csv}")

# Sidebar Pengaturan
with st.sidebar:
    st.header("⚙️ Pengaturan Pengujian")
    mode_data = st.radio(
        "Mode Dataset Tersimpan:",
        [
            "Kaggle Weather Dataset (Kelipatan Jam)",
            "Sensor Cuaca Variatif (Rekursi Lebih Dalam)",
        ],
        help=(
            "Mode Kaggle memakai interval stasiun A-G (kelipatan 3600 detik). "
            "Mode Variatif memakai interval sensor campuran agar kedalaman rekursi lebih panjang."
        ),
    )

    resolusi_grafik = st.slider(
        "Jumlah titik grafik (rentang 1 s/d n)",
        min_value=5,
        max_value=40,
        value=15,
        help=(
            "Jumlah titik sampel yang diplot dari data ke-1 sampai ke-n. "
            "Jika n lebih kecil dari nilai ini, semua data 1..n diukur satu per satu."
        ),
    )

    st.divider()
    st.info(
        f"**Batas Input Data:**\n"
        f"- Minimal: **{MIN_STASIUN:,}** stasiun\n"
        f"- Maksimal: **{MAX_STASIUN:,}** stasiun\n\n"
        f"**Parameter Pengukuran (Default):**\n"
        f"- Pengulangan per timer: **{DEFAULT_ULANG}x**\n"
        f"- Stabilisasi median: **{DEFAULT_RUNS}x percobaan**\n\n"
        "**Kompleksitas Waktu:**\n"
        "$O(n \\log(\\min(a,b)))$\n\n"
        "**Kompleksitas Ruang:**\n"
        "- Iteratif: $O(1)$\n"
        "- Rekursif: $O(\\log(\\min(a,b)))$"
    )

data_tersimpan = generate_pool_stasiun(mode_data, STASIUN_DASAR["Interval (detik)"].tolist())

tab1, tab2 = st.tabs([
    "📈 Uji Kecepatan & Grafik (Data ke-1 s/d n)",
    "🗂️ Referensi Data Stasiun",
])

# ------------------------------------------
# TAB 1: INPUT N & GRAFIK PERBANDINGAN 1..N
# ------------------------------------------
with tab1:
    st.subheader("Tentukan Banyak Data Stasiun (n)")

    col_inp, col_btn = st.columns([3, 1], vertical_alignment="bottom")
    with col_inp:
        n_input = st.number_input(
            f"Masukkan banyak data stasiun cuaca (Min: {MIN_STASIUN:,} | Maks: {MAX_STASIUN:,} data):",
            min_value=MIN_STASIUN,
            max_value=MAX_STASIUN,
            value=5000,
            step=500,
            help=f"Data tersimpan maksimal {MAX_STASIUN:,} stasiun. Aplikasi mengukur pertumbuhan kecepatan dari data ke-1 sampai ke-n.",
        )
    with col_btn:
        jalankan = st.button("🚀 Run & Plot Grafik", type="primary", use_container_width=True)

    st.caption(
        f"ℹ️ Rentang input yang diizinkan: **{MIN_STASIUN:,} hingga {MAX_STASIUN:,} stasiun**. "
        f"Setiap titik diukur otomatis dengan {DEFAULT_ULANG}x pengulangan (diambil median dari {DEFAULT_RUNS}x percobaan)."
    )

    if jalankan:
        titik_uji = buat_titik_uji(int(n_input), resolusi_grafik)
        baris = []
        progress = st.progress(0, text="Memulai pengujian dari data ke-1...")

        for idx, k in enumerate(titik_uji):
            progress.progress(
                (idx + 1) / len(titik_uji),
                text=f"Mengukur data ke-1 s/d ke-{k:,} (target n = {n_input:,})...",
            )
            subset = data_tersimpan[:k]
            fpb_i, t_i = ukur_waktu(fpb_banyak_iteratif, subset)
            fpb_r, t_r = ukur_waktu(fpb_banyak_rekursif, subset)

            assert fpb_i == fpb_r, f"Hasil FPB tidak cocok pada k={k}"

            selisih_signed = t_r - t_i
            rasio = (t_r / t_i) if t_i > 0 else 1.0
            pemenang = "Iteratif" if t_i <= t_r else "Rekursif"

            baris.append({
                "Jumlah Data (1..k)": k,
                "FPB (detik)": fpb_i,
                "Iteratif (ms)": round(t_i, 4),
                "Rekursif (ms)": round(t_r, 4),
                "Selisih Rek - Iter (ms)": round(selisih_signed, 4),
                "Rasio (Rek/Iter)": round(rasio, 2),
                "Lebih Cepat": pemenang,
            })

        # Validasi titik akhir terhadap math.gcd bawaan Python
        fpb_ref = reduce(gcd, data_tersimpan[: int(n_input)])
        assert baris[-1]["FPB (detik)"] == fpb_ref, "FPB akhir tidak cocok dengan math.gcd!"

        progress.empty()
        st.session_state["hasil_df"] = pd.DataFrame(baris)
        st.session_state["meta"] = {
            "n": int(n_input),
            "mode": mode_data,
            "fpb_akhir": baris[-1]["FPB (detik)"],
        }

    # Tampilkan Hasil & Grafik
    if "hasil_df" in st.session_state:
        df_hasil = st.session_state["hasil_df"]
        meta = st.session_state["meta"]
        akhir = df_hasil.iloc[-1]

        st.success(
            f"**Hasil Pengujian (n = {meta['n']:,} stasiun | {meta['mode']}):** "
            f"Interval pengamatan bersama (FPB) = **{format_durasi(int(meta['fpb_akhir']))}**"
        )

        # Ringkasan Metrik
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"Iteratif (n = {meta['n']:,})", f"{akhir['Iteratif (ms)']:.3f} ms")
        m2.metric(
            f"Rekursif (n = {meta['n']:,})",
            f"{akhir['Rekursif (ms)']:.3f} ms",
            delta=f"{akhir['Selisih Rek - Iter (ms)']:+.3f} ms",
            delta_color="inverse",
        )
        m3.metric("Rasio (Rekursif / Iteratif)", f"{akhir['Rasio (Rek/Iter)']:.2f}x")
        m4.metric("Lebih Cepat", str(akhir["Lebih Cepat"]))

        # Grafik Utama: Pertumbuhan Kecepatan 1..n
        st.markdown(f"### Grafik Perbandingan Kecepatan (Data ke-1 s/d ke-{meta['n']:,})")

        fig_main, ax_main = plt.subplots(figsize=(10, 4.8))
        x_vals = df_hasil["Jumlah Data (1..k)"]
        y_iter = df_hasil["Iteratif (ms)"]
        y_rek = df_hasil["Rekursif (ms)"]

        ax_main.plot(x_vals, y_iter, marker="o", linewidth=2, label="Iteratif", color="#1f77b4")
        ax_main.plot(x_vals, y_rek, marker="s", linewidth=2, label="Rekursif", color="#ff7f0e")
        ax_main.fill_between(
            x_vals, y_iter, y_rek, alpha=0.12, color="#ff7f0e", label="Selisih Overhead Rekursif"
        )

        ax_main.set_title(
            f"Pertumbuhan Waktu Eksekusi FPB Euclidean (Data 1 s/d {meta['n']:,} | {DEFAULT_ULANG}x ulang, median {DEFAULT_RUNS} run)"
        )
        ax_main.set_xlabel("Jumlah Data Stasiun (k dari 1 sampai n)")
        ax_main.set_ylabel("Waktu Eksekusi (ms)")
        ax_main.grid(True, linestyle="--", alpha=0.5)
        ax_main.legend()
        fig_main.tight_layout()
        st.pyplot(fig_main)
        plt.close(fig_main)

        # Grafik Pendukung: Log-Log & Batang Selisih
        col_g1, col_g2 = st.columns(2)

        with col_g1:
            fig_log, ax_log = plt.subplots(figsize=(6.5, 4.2))
            ax_log.loglog(x_vals, np.maximum(y_iter, 1e-6), marker="o", label="Iteratif", color="#1f77b4")
            ax_log.loglog(x_vals, np.maximum(y_rek, 1e-6), marker="s", label="Rekursif", color="#ff7f0e")
            ax_log.set_title("Grafik Skala Log-Log (Data ke-1 s/d n)")
            ax_log.set_xlabel("Jumlah Data (k) [skala log]")
            ax_log.set_ylabel("Waktu (ms) [skala log]")
            ax_log.grid(True, which="both", linestyle="--", alpha=0.45)
            ax_log.legend()
            fig_log.tight_layout()
            st.pyplot(fig_log)
            plt.close(fig_log)

        with col_g2:
            fig_diff, ax_diff = plt.subplots(figsize=(6.5, 4.2))
            selisih_vals = df_hasil["Selisih Rek - Iter (ms)"]
            warna_bar = ["#ff7f0e" if v >= 0 else "#1f77b4" for v in selisih_vals]
            ax_diff.bar(range(len(x_vals)), selisih_vals, color=warna_bar, alpha=0.85)
            ax_diff.axhline(0, color="black", linewidth=0.9)
            ax_diff.set_xticks(range(len(x_vals)))
            ax_diff.set_xticklabels([f"{v:,}" for v in x_vals], rotation=45, ha="right", fontsize=8)
            ax_diff.set_title("Selisih Waktu (Rekursif − Iteratif)")
            ax_diff.set_xlabel("Jumlah Data (k)")
            ax_diff.set_ylabel("Selisih (ms) [>0 berarti Iteratif lebih cepat]")
            ax_diff.grid(axis="y", linestyle="--", alpha=0.45)
            fig_diff.tight_layout()
            st.pyplot(fig_diff)
            plt.close(fig_diff)

        # Tabel Detail & Tombol Unduh
        st.markdown("### Tabel Detail Pengukuran (Data ke-1 s/d n)")
        st.dataframe(df_hasil, use_container_width=True, hide_index=True)

        csv_bytes = df_hasil.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Unduh Hasil Benchmark (CSV)",
            data=csv_bytes,
            file_name=f"benchmark_fpb_1_sd_{meta['n']}.csv",
            mime="text/csv",
        )

# ------------------------------------------
# TAB 2: REFERENSI DATA STASIUN TERSIMPAN
# ------------------------------------------
with tab2:
    st.subheader("Interval Stasiun Dasar (Hasil Ekstraksi Dataset Cuaca)")
    st.dataframe(
        STASIUN_DASAR[["Stasiun", "Frekuensi (jam)", "Interval (detik)"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Contoh FPB Kombinasi Beberapa Stasiun")
    interval_map = dict(zip(STASIUN_DASAR["Kode"], STASIUN_DASAR["Interval (detik)"]))
    kombinasi = {
        "A - B": ["A", "B"],
        "A - C - D": ["A", "C", "D"],
        "B - D - E": ["B", "D", "E"],
        "B - E - F - G": ["B", "E", "F", "G"],
        "Semua Stasiun (A - G)": list(interval_map.keys()),
    }
    contoh = []
    for label, sts in kombinasi.items():
        val = reduce(gcd, [interval_map[s] for s in sts])
        contoh.append({
            "Kombinasi": label,
            "Interval (detik)": ", ".join(str(interval_map[s]) for s in sts),
            "FPB (detik)": val,
            "FPB (jam)": val / 3600,
        })
    st.dataframe(pd.DataFrame(contoh), use_container_width=True, hide_index=True)

    st.subheader(f"Cuplikan Pool Data Tersimpan di Memori (Total {MAX_STASIUN:,} Stasiun)")
    jml_preview = st.slider("Tampilkan berapa data pertama?", 10, 500, 50, step=10)
    df_preview = pd.DataFrame({
        "Data ke-": range(1, jml_preview + 1),
        "Interval Pencatatan (detik)": data_tersimpan[:jml_preview],
        "Interval (menit)": [x / 60 for x in data_tersimpan[:jml_preview]],
    })
    st.dataframe(df_preview, use_container_width=True, hide_index=True)
