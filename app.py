import base64
import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor

# ==============================================================================
# KONFIGURASI HALAMAN WEB
# ==============================================================================
st.set_page_config(
    page_title="Himar Coffee Garut — Dasbor Analitik & Prediksi Penjualan",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==============================================================================
# FUNGSI MEMUAT GAMBAR BACKGROUND LOKAL KE BASE64 CSS
# ==============================================================================
@st.cache_data
def get_base64_image(image_path: str) -> str:
    if not os.path.exists(image_path):
        return ""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode("utf-8")


bg_base64 = get_base64_image("background dashboard himar.png")

if bg_base64:
    st_app_bg_css = f"""
    .stApp {{
        background-color: #F6EDE3;
        background-image:
            linear-gradient(rgba(246, 237, 227, 0.25), rgba(246, 237, 227, 0.25)),
            url("data:image/png;base64,{bg_base64}");
        background-size: cover;
        background-position: center center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--espresso);
    }}
    """
else:
    st_app_bg_css = """
    .stApp {
        background-color: var(--bg-cream);
        background-image:
            radial-gradient(ellipse at 82% -8%, rgba(214, 179, 142, 0.42) 0%, transparent 50%),
            radial-gradient(ellipse at 15% 4%, rgba(232, 211, 188, 0.55) 0%, transparent 45%);
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: var(--espresso);
    }
    """

# ==============================================================================
# CUSTOM CSS — HEADER DI ATAS, NAVBAR DI BAWAH, SIDEBAR ESPRESSO & ZERO-SCROLL
# ==============================================================================
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {{
    --bg-cream: #F6EDE3;
    --bg-card: #FDF9F4;
    --bg-icon: #EFE2D2;
    --espresso: #4A2C18;
    --espresso-dark: #2E190C;
    --caramel: #D67D29;
    --caramel-soft: #E5984B;
    --latte-text: #7A5C48;
    --border-latte: #E5D5C3;
}}

/* Header transparan tanpa memakan tinggi layar, tombol sidebar tetap aktif */
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0px !important;
    overflow: visible !important;
    pointer-events: none !important;
}}
header[data-testid="stHeader"] [data-testid="stToolbar"],
header[data-testid="stHeader"] [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {{
    pointer-events: auto !important;
    visibility: visible !important;
    display: flex !important;
}}

/* Tombol pembuka sidebar (>>) bertema krem kopi di pojok kiri atas */
[data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"] {{
    top: 0.45rem !important;
    left: 0.45rem !important;
    background-color: #EFE2D2 !important;
    border: 1px solid #E5D5C3 !important;
    border-radius: 8px !important;
    padding: 2px 6px !important;
    box-shadow: 0 2px 6px rgba(74, 44, 24, 0.12) !important;
}}
[data-testid="collapsedControl"] svg,
[data-testid="stSidebarCollapsedControl"] svg {{
    fill: #4A2C18 !important;
    color: #4A2C18 !important;
}}

/* Sembunyikan hanya menu titik tiga & tombol Deploy/Fork di kanan atas */
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{
    display: none !important;
}}

/* Latar belakang utama (menggunakan background dashboard himar.png) */
{st_app_bg_css}

/* Container utama presisi agar muat 1 layar tanpa scrollbar */
.block-container {{
    padding-top: 0.55rem !important;
    padding-bottom: 0.35rem !important;
    padding-left: 2.6rem !important;
    padding-right: 1.6rem !important;
    max-width: 100% !important;
}}

/* Jarak vertikal seimbang antar elemen di halaman utama */
.main div[data-testid="stVerticalBlock"] > div {{
    gap: 0.38rem !important;
}}

/* ==========================================================================
   STYLING SIDEBAR — TEMA ESPRESSO DARK BROWN & COMPACT TOP HEADER
   ========================================================================== */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #3D2312 0%, #2A160A 100%) !important;
    border-right: 1px solid #59351E !important;
    box-shadow: 4px 0 18px rgba(32, 16, 6, 0.25) !important;
}}

/* Hilangkan ruang kosong berlebih di atas logo sidebar */
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {{
    padding: 0.45rem 0.75rem 0 0.75rem !important;
    height: auto !important;
    min-height: 2rem !important;
    margin-bottom: -0.75rem !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
    padding-top: 0rem !important;
    padding-left: 0.95rem !important;
    padding-right: 0.95rem !important;
    padding-bottom: 1rem !important;
}}
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{
    gap: 0.45rem !important;
}}

/* Warna teks dasar di sidebar */
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span {{
    color: #F5EBE0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}

/* Kartu Header Brand di Puncak Sidebar */
.sidebar-brand-card {{
    display: flex;
    align-items: center;
    gap: 11px;
    background: rgba(255, 248, 240, 0.06);
    border: 1px solid rgba(229, 152, 75, 0.28);
    border-radius: 12px;
    padding: 9px 11px;
    margin-top: 2px;
    margin-bottom: 6px;
}}
.sidebar-brand-icon {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    background: linear-gradient(135deg, #D67D29 0%, #A85B16 100%);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 3px 8px rgba(0, 0, 0, 0.25);
}}
.sidebar-brand-info {{
    line-height: 1.2;
}}
.sidebar-brand-name {{
    font-size: 14.5px;
    font-weight: 800;
    color: #FDF9F4 !important;
    letter-spacing: 0.4px;
}}
.sidebar-brand-loc {{
    font-size: 11px;
    font-weight: 500;
    color: #D8C2AE !important;
    margin-top: 2px;
}}

/* Judul Section di Sidebar */
.sidebar-section-label {{
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #E5984B !important;
    border-bottom: 1px solid rgba(255, 248, 240, 0.12);
    padding-bottom: 4px;
    margin-top: 6px;
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 6px;
}}

/* Radio Button Custom di Sidebar */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
    background: rgba(255, 248, 240, 0.04);
    border: 1px solid rgba(255, 248, 240, 0.1);
    border-radius: 10px;
    padding: 6px 8px;
    gap: 4px !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    padding: 3px 4px !important;
    border-radius: 6px !important;
    font-size: 12.5px !important;
    transition: background 0.15s ease;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
    background: rgba(214, 125, 41, 0.18) !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] div:first-child {{
    border-color: var(--caramel) !important;
    background-color: var(--caramel) !important;
}}

/* Input Box: Selectbox, MultiSelect, DateInput, TextInput */
section[data-testid="stSidebar"] .stSelectbox > div > div,
section[data-testid="stSidebar"] .stMultiSelect > div > div,
section[data-testid="stSidebar"] .stDateInput > div > div,
section[data-testid="stSidebar"] .stTextInput > div > div {{
    background-color: #4E2E19 !important;
    border: 1px solid #73472A !important;
    color: #FDF9F4 !important;
    border-radius: 9px !important;
    font-size: 12.5px !important;
}}
section[data-testid="stSidebar"] .stSelectbox > div > div:hover,
section[data-testid="stSidebar"] .stMultiSelect > div > div:hover,
section[data-testid="stSidebar"] .stDateInput > div > div:hover,
section[data-testid="stSidebar"] .stTextInput > div > div:hover {{
    border-color: var(--caramel) !important;
}}

/* Tag Kategori & Kanal di MultiSelect */
section[data-testid="stSidebar"] span[data-baseweb="tag"] {{
    background-color: #B8651B !important;
    border: 1px solid #E5984B !important;
    color: #FFFFFF !important;
    border-radius: 6px !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    padding: 1px 6px !important;
}}
section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {{
    fill: #FFFFFF !important;
}}

/* File Uploader di Sidebar */
section[data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] {{
    background-color: #4E2E19 !important;
    border: 1px dashed #9E663D !important;
    border-radius: 10px !important;
    padding: 8px !important;
}}
section[data-testid="stSidebar"] section[data-testid="stFileUploaderDropzone"] button {{
    background-color: var(--caramel) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 7px !important;
    font-size: 11.5px !important;
}}

/* Header Brand Ringkas (Icon + Title + Subtitle sejajar dalam 1 baris) */
.brand-inline-bar {{
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 0;
    margin-bottom: 2px;
}}
.brand-logo-sm {{
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(145deg, #5A361E, #382010);
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 3px 8px rgba(74, 44, 24, 0.2);
    flex-shrink: 0;
}}
.brand-title-sm {{
    font-size: 19px;
    font-weight: 800;
    color: var(--espresso);
    letter-spacing: -0.3px;
    white-space: nowrap;
}}
.brand-divider-dot {{
    color: #B89B84;
    font-size: 15px;
    font-weight: 700;
}}
.brand-subtitle-inline {{
    font-size: 12.5px;
    font-weight: 500;
    color: var(--latte-text);
    white-space: nowrap;
}}

/* Navigator Pill Capsule Tepat di Bawah Header */
.stTabs {{
    margin-top: 2px !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    display: inline-flex !important;
    gap: 4px !important;
    background-color: rgba(239, 226, 210, 0.92) !important;
    padding: 4px !important;
    border-radius: 50px !important;
    border: 1px solid var(--border-latte) !important;
    width: fit-content !important;
    box-shadow: inset 0 1px 2px rgba(74, 44, 24, 0.08) !important;
    margin-bottom: 4px !important;
    backdrop-filter: blur(4px);
}}
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] {{
    display: none !important;
}}
.stTabs button[data-baseweb="tab"] {{
    height: 30px !important;
    min-height: 30px !important;
    border-radius: 50px !important;
    padding: 0 16px !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    color: var(--latte-text) !important;
    background-color: transparent !important;
    border: none !important;
    transition: all 0.2s ease !important;
}}
.stTabs button[data-baseweb="tab"]:hover {{
    color: var(--espresso) !important;
    background-color: rgba(253, 249, 244, 0.55) !important;
}}
.stTabs button[data-baseweb="tab"][aria-selected="true"] {{
    background: linear-gradient(135deg, #56341D 0%, #3E2413 100%) !important;
    color: #FDF9F4 !important;
    border-radius: 50px !important;
    box-shadow: 0 2px 8px rgba(74, 44, 24, 0.22) !important;
}}

/* 4 Kartu KPI Sejajar & Ringkas */
.kpi-card {{
    background-color: rgba(253, 249, 244, 0.94);
    border: 1px solid var(--border-latte);
    border-radius: 13px;
    padding: 8px 13px;
    display: flex;
    align-items: center;
    gap: 11px;
    box-shadow: 0 2px 8px rgba(74, 44, 24, 0.05);
    height: 58px;
    box-sizing: border-box;
    overflow: hidden;
    backdrop-filter: blur(4px);
}}
.kpi-icon-circle {{
    width: 36px;
    height: 36px;
    border-radius: 50%;
    background-color: var(--bg-icon);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.kpi-text-wrap {{
    min-width: 0;
    flex: 1;
}}
.kpi-label {{
    font-size: 10.5px;
    font-weight: 600;
    color: var(--latte-text);
    margin-bottom: 1px;
    white-space: nowrap;
}}
.kpi-value {{
    font-size: clamp(14.5px, 1.28vw, 18px);
    font-weight: 800;
    color: var(--espresso);
    line-height: 1.15;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}}
.kpi-sub {{
    font-size: 10px;
    color: #9A7B65;
    white-space: nowrap;
}}

/* Container Kartu Grafik */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: rgba(253, 249, 244, 0.94);
    border: 1px solid var(--border-latte) !important;
    border-radius: 14px !important;
    padding: 7px 12px !important;
    box-shadow: 0 2px 8px rgba(74, 44, 24, 0.05);
    backdrop-filter: blur(4px);
}}

.section-card-title {{
    font-size: 13px;
    font-weight: 700;
    color: var(--espresso);
    margin-bottom: 1px;
    display: flex;
    align-items: center;
    gap: 6px;
}}

/* Tombol Download */
.stDownloadButton > button {{
    background-color: var(--espresso) !important;
    color: #FDF9F4 !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 0.4rem 0.9rem !important;
}}
.stDownloadButton > button:hover {{
    background-color: var(--caramel) !important;
    color: #FFFFFF !important;
}}
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# IKON SVG RINGKAS UNTUK HEADER, SIDEBAR & KARTU KPI
# ==============================================================================
SVG_LOGO_CUP = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FDF9F4" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/>
  <line x1="6" y1="2" x2="6" y2="4"/><line x1="10" y1="2" x2="10" y2="4"/><line x1="14" y1="2" x2="14" y2="4"/>
</svg>
"""

SVG_KPI_CUP = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/>
</svg>
"""

SVG_KPI_COIN = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <circle cx="12" cy="12" r="9"/><path d="M14.8 9A2 2 0 0 0 13 8h-2a2 2 0 0 0 0 4h2a2 2 0 0 1 0 4h-2a2 2 0 0 1-1.8-1"/><path d="M12 6v2m0 8v2"/>
</svg>
"""

SVG_KPI_CAL = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/>
</svg>
"""

SVG_KPI_TAG = """
<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
  <path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/>
</svg>
"""


# ==============================================================================
# FUNGSI PEMUATAN & PRA-PEMROSESAN DATA
# ==============================================================================
@st.cache_data
def load_excel_bundle(source) -> dict:
    xls = pd.ExcelFile(source)
    return {sheet: pd.read_excel(xls, sheet_name=sheet) for sheet in xls.sheet_names}


def preprocess_transactions(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    if "Label_Data" not in df.columns:
        df["Label_Data"] = "DATA_RIIL_POS"
    if "Ada_Event" not in df.columns:
        df["Ada_Event"] = "Tidak"
    if "Kanal_Penjualan" not in df.columns:
        df["Kanal_Penjualan"] = "Outlet"

    hari_map = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }
    df["Hari_Angka"] = df["Tanggal"].dt.dayofweek
    df["Nama_Hari"] = df["Hari_Angka"].map(hari_map)
    df["Tipe_Hari"] = np.where(df["Hari_Angka"].isin([5, 6]), "Weekend", "Weekday")
    return df


# ==============================================================================
# FUNGSI PELATIHAN MODEL PREDIKTIF UNTUK SIMULATOR & FORECASTING
# ==============================================================================
@st.cache_resource
def train_demand_model(df: pd.DataFrame):
    daily = (
        df.groupby("Tanggal")
        .agg(
            Total_Cup=("Jumlah", "sum"),
            Total_Omset_Bersih=("Penjualan_Bersih_Rp", "sum"),
            Ada_Event=("Ada_Event", lambda x: 1 if "Ya" in set(x) else 0),
        )
        .reset_index()
        .sort_values("Tanggal")
        .reset_index(drop=True)
    )

    daily["DayOfWeek"] = daily["Tanggal"].dt.dayofweek
    daily["Is_Saturday"] = (daily["DayOfWeek"] == 5).astype(int)
    daily["Is_Weekend"] = daily["DayOfWeek"].isin([5, 6]).astype(int)
    daily["Is_Payday"] = (
        daily["Tanggal"]
        .dt.day.isin([25, 26, 27, 28, 29, 30, 31, 1, 2, 3, 4, 5])
        .astype(int)
    )
    daily["Lag_1_Cup"] = daily["Total_Cup"].shift(1).bfill()
    daily["Rolling_7_Cup"] = (
        daily["Total_Cup"].rolling(window=7, min_periods=1).mean().shift(1).bfill()
    )

    feature_cols = [
        "DayOfWeek",
        "Is_Saturday",
        "Is_Weekend",
        "Is_Payday",
        "Ada_Event",
        "Lag_1_Cup",
        "Rolling_7_Cup",
    ]

    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42)
    model.fit(daily[feature_cols], daily["Total_Cup"])

    avg_price_per_cup = daily["Total_Omset_Bersih"].sum() / max(
        daily["Total_Cup"].sum(), 1
    )
    return model, daily, feature_cols, avg_price_per_cup


# ==============================================================================
# SIDEBAR: PEMBARUAN DATA & FILTER ANALISIS BISNIS
# ==============================================================================
st.sidebar.markdown(
    f"""
    <div class="sidebar-brand-card">
        <div class="sidebar-brand-icon">{SVG_LOGO_CUP}</div>
        <div class="sidebar-brand-info">
            <div class="sidebar-brand-name">HIMAR COFFEE</div>
            <div class="sidebar-brand-loc">Garut • Coffee &amp; Community</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown(
    '<div class="sidebar-section-label">📂 Sumber Data Penjualan</div>',
    unsafe_allow_html=True,
)
data_source_mode = st.sidebar.radio(
    "Pilih Sumber Data:",
    [
        "Data Utama Himar Coffee",
        "Unggah Laporan POS Baru (.xlsx / .csv)",
        "Koneksi Google Sheets / URL CSV",
    ],
    label_visibility="collapsed",
)

bundle = {}
if data_source_mode == "Unggah Laporan POS Baru (.xlsx / .csv)":
    uploaded_file = st.sidebar.file_uploader(
        "Unggah File Penjualan:", type=["xlsx", "csv"]
    )
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            bundle["Transaksi"] = pd.read_csv(uploaded_file)
        else:
            bundle = load_excel_bundle(uploaded_file)
        st.sidebar.success(f"Data diperbarui: {uploaded_file.name}")
    else:
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
elif data_source_mode == "Koneksi Google Sheets / URL CSV":
    remote_url = st.sidebar.text_input(
        "URL CSV:",
        placeholder="https://docs.google.com/spreadsheets/d/.../export?format=csv",
    )
    if remote_url:
        try:
            bundle["Transaksi"] = pd.read_csv(remote_url)
            st.sidebar.success("Terhubung ke Google Sheets!")
        except Exception as e:
            st.sidebar.error(f"Gagal memuat URL: {e}")
            bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
    else:
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
else:
    bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")

df_trx = preprocess_transactions(bundle["Transaksi"])

st.sidebar.markdown(
    '<div class="sidebar-section-label">🎛️ Filter Tampilan</div>',
    unsafe_allow_html=True,
)
cakupan_data = st.sidebar.selectbox(
    "Cakupan Data:",
    [
        "Semua Data (Juli–Desember 2026)",
        "Data Kasir POS Riil (Oktober 2026)",
    ],
)

if cakupan_data == "Data Kasir POS Riil (Oktober 2026)" and (
    "DATA_RIIL_POS" in df_trx["Label_Data"].values
):
    df_scope = df_trx[df_trx["Label_Data"] == "DATA_RIIL_POS"].copy()
else:
    df_scope = df_trx.copy()

min_date, max_date = df_scope["Tanggal"].min().date(), df_scope["Tanggal"].max().date()
date_range = st.sidebar.date_input(
    "Rentang Tanggal:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

kategori_options = sorted(df_scope["Nama_Kategori"].dropna().unique().tolist())
selected_kategori = st.sidebar.multiselect(
    "Kategori Menu:", options=kategori_options, default=kategori_options
)

kanal_options = sorted(df_scope["Kanal_Penjualan"].dropna().unique().tolist())
selected_kanal = st.sidebar.multiselect(
    "Kanal Penjualan:", options=kanal_options, default=kanal_options
)

if len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

df_filtered = df_scope[
    (df_scope["Tanggal"] >= start_d)
    & (df_scope["Tanggal"] <= end_d)
    & (df_scope["Nama_Kategori"].isin(selected_kategori))
    & (df_scope["Kanal_Penjualan"].isin(selected_kanal))
].copy()

if df_filtered.empty:
    st.warning("Data kosong untuk kombinasi filter ini. Silakan sesuaikan filter di sidebar.")
    st.stop()


# ==============================================================================
# HEADER BRAND DI ATAS, NAVIGATOR DI BAWAH HEADER
# ==============================================================================
st.markdown(
    f"""
    <div class="brand-inline-bar">
        <div class="brand-logo-sm">{SVG_LOGO_CUP}</div>
        <span class="brand-title-sm">Himar Coffee Garut</span>
        <span class="brand-divider-dot">•</span>
        <span class="brand-subtitle-inline">Dasbor Analitik & Prediksi Penjualan</span>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_bisnis, tab_prediksi = st.tabs(
    ["📊 Ringkasan Bisnis & Tren", "🔮 Simulasi & Prediksi Permintaan"]
)


# ==============================================================================
# TAB 1: RINGKASAN BISNIS & ANALISIS OPERASIONAL (1 LAYAR PENUH TANPA SCROLL)
# ==============================================================================
with tab_bisnis:
    total_cup = int(df_filtered["Jumlah"].sum())
    total_omset = int(df_filtered["Penjualan_Bersih_Rp"].sum())
    total_trx = int(df_filtered["ID_Transaksi"].nunique())
    avg_order_val = total_omset / max(total_trx, 1)

    daily_agg = (
        df_filtered.groupby(["Tanggal", "Tipe_Hari", "Nama_Hari", "Ada_Event"])
        .agg(Cup=("Jumlah", "sum"), Omset=("Penjualan_Bersih_Rp", "sum"))
        .reset_index()
    )
    avg_daily_cup = daily_agg["Cup"].mean()

    # 4 KARTU KPI SEJAJAR DALAM SATU BARIS
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-circle">{SVG_KPI_CUP}</div>
                <div class="kpi-text-wrap">
                    <div class="kpi-label">Total Penjualan</div>
                    <div class="kpi-value">{total_cup:,} Cup</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-circle">{SVG_KPI_COIN}</div>
                <div class="kpi-text-wrap">
                    <div class="kpi-label">Pendapatan Bersih</div>
                    <div class="kpi-value">Rp {total_omset:,.0f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-circle">{SVG_KPI_CAL}</div>
                <div class="kpi-text-wrap">
                    <div class="kpi-label">Rata-Rata Harian</div>
                    <div class="kpi-value">{avg_daily_cup:.1f} Cup / Hari</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-circle">{SVG_KPI_TAG}</div>
                <div class="kpi-text-wrap">
                    <div class="kpi-label">Rata-Rata Per Struk</div>
                    <div class="kpi-value">Rp {avg_order_val:,.0f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # KARTU GRAFIK TREN PENJUALAN HARIAN
    with st.container(border=True):
        st.markdown(
            '<div class="section-card-title">📈 Tren Penjualan Harian & Momen Event Komunitas</div>',
            unsafe_allow_html=True,
        )
        fig_trend = px.line(
            daily_agg,
            x="Tanggal",
            y="Cup",
            color="Tipe_Hari",
            markers=True,
            labels={
                "Cup": "Jumlah (Cup)",
                "Tanggal": "",
                "Tipe_Hari": "Kategori",
            },
            color_discrete_map={"Weekday": "#5C4033", "Weekend": "#D67D29"},
        )
        fig_trend.update_traces(
            line=dict(width=1.8),
            marker=dict(size=4.5, line=dict(width=0.9, color="#FDF9F4")),
        )
        event_days = daily_agg[daily_agg["Ada_Event"] == "Ya"]
        if not event_days.empty:
            fig_trend.add_trace(
                go.Scatter(
                    x=event_days["Tanggal"],
                    y=event_days["Cup"],
                    mode="markers",
                    name="Event Komunitas",
                    marker=dict(color="#C0392B", size=9, symbol="star"),
                )
            )
        fig_trend.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", color="#4A2C18", size=10.5),
            xaxis=dict(showgrid=False, linecolor="#E5D5C3", title=None),
            yaxis=dict(
                gridcolor="rgba(229, 213, 195, 0.55)",
                zeroline=False,
                title="Jumlah Penjualan",
            ),
            legend=dict(
                title="Kategori",
                orientation="v",
                x=1.01,
                y=1,
                font=dict(size=10),
            ),
            margin=dict(l=4, r=4, t=2, b=2),
            height=145,
        )
        st.plotly_chart(
            fig_trend, use_container_width=True, config={"displayModeBar": False}
        )

    # DUA KOLOM BAWAH: TOP 10 MENU TERLARIS & RATA-RATA PENJUALAN PER HARI
    col_left, col_right = st.columns(2)

    with col_left:
        with st.container(border=True):
            st.markdown(
                '<div class="section-card-title">🏆 Top 10 Menu Terlaris</div>',
                unsafe_allow_html=True,
            )
            top_prod = (
                df_filtered.groupby(["Nama_Produk", "Nama_Kategori"])
                .agg(Total_Cup=("Jumlah", "sum"))
                .reset_index()
                .sort_values("Total_Cup", ascending=False)
                .head(10)
            )
            coffee_palette = [
                "#4A2C18",
                "#8C4A27",
                "#C86D2D",
                "#E09F5A",
                "#6F4E37",
                "#A67B5B",
                "#B84A39",
                "#5C4033",
                "#D4A373",
                "#7F5539",
            ]
            fig_prod = px.bar(
                top_prod.sort_values("Total_Cup", ascending=True),
                x="Total_Cup",
                y="Nama_Produk",
                color="Nama_Kategori",
                orientation="h",
                text="Total_Cup",
                color_discrete_sequence=coffee_palette,
                labels={
                    "Total_Cup": "Jumlah Penjualan",
                    "Nama_Produk": "",
                    "Nama_Kategori": "Kategori",
                },
            )
            fig_prod.update_traces(
                textposition="inside",
                insidetextanchor="end",
                textfont=dict(color="#FFFFFF", size=9.5, family="Plus Jakarta Sans"),
                marker_line_width=0,
            )
            fig_prod.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", color="#4A2C18", size=10),
                xaxis=dict(
                    gridcolor="rgba(229, 213, 195, 0.55)",
                    zeroline=False,
                    title=None,
                ),
                yaxis=dict(showgrid=False, title=None),
                legend=dict(title=None, font=dict(size=9.5)),
                margin=dict(l=2, r=4, t=2, b=2),
                height=168,
            )
            st.plotly_chart(
                fig_prod, use_container_width=True, config={"displayModeBar": False}
            )

    with col_right:
        with st.container(border=True):
            st.markdown(
                '<div class="section-card-title">📊 Rata-Rata Penjualan per Hari</div>',
                unsafe_allow_html=True,
            )
            urutan_hari = [
                "Senin",
                "Selasa",
                "Rabu",
                "Kamis",
                "Jumat",
                "Sabtu",
                "Minggu",
            ]
            hari_agg = (
                daily_agg.groupby("Nama_Hari")
                .agg(Rata_Cup=("Cup", "mean"))
                .reindex(urutan_hari)
                .dropna()
                .reset_index()
            )
            fig_day = px.bar(
                hari_agg,
                x="Nama_Hari",
                y="Rata_Cup",
                text=hari_agg["Rata_Cup"].round(1),
                color="Rata_Cup",
                color_continuous_scale=["#F3DEC8", "#D69A64", "#8C522B", "#4A2C18"],
                labels={"Nama_Hari": "Hari", "Rata_Cup": "Rata-Rata (Cup / Hari)"},
            )
            fig_day.update_traces(
                textposition="outside",
                textfont=dict(color="#4A2C18", size=10, family="Plus Jakarta Sans"),
                marker_line_width=0,
            )
            fig_day.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", color="#4A2C18", size=10),
                xaxis=dict(showgrid=False, title=None),
                yaxis=dict(
                    gridcolor="rgba(229, 213, 195, 0.55)",
                    zeroline=False,
                    title="Rata-Rata Penjualan",
                    range=[0, hari_agg["Rata_Cup"].max() * 1.24],
                ),
                coloraxis_colorbar=dict(
                    title="Cup/Hari", thickness=9, len=0.75, tickfont=dict(size=9)
                ),
                margin=dict(l=2, r=4, t=2, b=2),
                height=168,
            )
            st.plotly_chart(
                fig_day, use_container_width=True, config={"displayModeBar": False}
            )


# ==============================================================================
# TAB 2: SIMULASI INTERAKTIF & PREDIKSI PERMINTAAN OPERASIONAL
# ==============================================================================
with tab_prediksi:
    model, daily_hist, feat_cols, avg_price_per_cup = train_demand_model(df_filtered)
    hari_map = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }

    with st.container(border=True):
        st.markdown(
            '<div class="section-card-title">🎛️ Simulator Skenario Operasional Harian</div>',
            unsafe_allow_html=True,
        )

        sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)
        default_sim_date = (daily_hist["Tanggal"].max() + pd.Timedelta(days=1)).date()

        with sim_col1:
            sim_date = st.date_input("Tanggal Rencana:", value=default_sim_date)
        with sim_col2:
            sim_event = st.selectbox(
                "Jadwal Event / Live Music:",
                ["Tidak Ada Event", "Ada Event Komunitas / Live Music"],
            )
        with sim_col3:
            sim_promo_boost = st.slider(
                "Efek Promo / Cuaca (%):",
                min_value=-30,
                max_value=50,
                value=0,
                step=5,
            )
        with sim_col4:
            sim_avg_price = st.number_input(
                "Asumsi Harga / Cup (Rp):",
                min_value=15000,
                max_value=60000,
                value=int(round(avg_price_per_cup, -2)),
                step=1000,
            )

        sim_ts = pd.to_datetime(sim_date)
        dow = sim_ts.dayofweek
        is_sat = int(dow == 5)
        is_wkd = int(dow in [5, 6])
        is_pay = int(sim_ts.day in [25, 26, 27, 28, 29, 30, 31, 1, 2, 3, 4, 5])
        ada_evt = int(sim_event == "Ada Event Komunitas / Live Music")

        X_sim = pd.DataFrame(
            [
                {
                    "DayOfWeek": dow,
                    "Is_Saturday": is_sat,
                    "Is_Weekend": is_wkd,
                    "Is_Payday": is_pay,
                    "Ada_Event": ada_evt,
                    "Lag_1_Cup": float(daily_hist["Total_Cup"].iloc[-1]),
                    "Rolling_7_Cup": float(daily_hist["Total_Cup"].tail(7).mean()),
                }
            ]
        )

        raw_pred_cup = float(model.predict(X_sim)[0])
        adjusted_cup = max(1, round(raw_pred_cup * (1 + sim_promo_boost / 100.0)))
        est_omset = adjusted_cup * sim_avg_price

        kebutuhan_kopi_kg = (adjusted_cup * 18) / 1000
        kebutuhan_susu_liter = (adjusted_cup * 150) / 1000
        rekomendasi_staf = (
            "3 Barista (Full)"
            if adjusted_cup >= 60
            else ("2 Barista + 1 Runner" if adjusted_cup >= 40 else "2 Barista (Normal)")
        )

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">{SVG_KPI_CUP}</div>
                    <div class="kpi-text-wrap">
                        <div class="kpi-label">Estimasi ({hari_map[dow]})</div>
                        <div class="kpi-value">{adjusted_cup} Cup</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">{SVG_KPI_COIN}</div>
                    <div class="kpi-text-wrap">
                        <div class="kpi-label">Proyeksi Omset</div>
                        <div class="kpi-value">Rp {est_omset:,.0f}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">{SVG_KPI_CAL}</div>
                    <div class="kpi-text-wrap">
                        <div class="kpi-label">Rekomendasi Shift</div>
                        <div class="kpi-value" style="font-size:15px;">{rekomendasi_staf}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">{SVG_KPI_TAG}</div>
                    <div class="kpi-text-wrap">
                        <div class="kpi-label">Kebutuhan Bahan</div>
                        <div class="kpi-value" style="font-size:15px;">{kebutuhan_kopi_kg:.2f} kg Kopi</div>
                        <div class="kpi-sub">{kebutuhan_susu_liter:.1f} L Susu • {adjusted_cup} Cup</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            '<div class="section-card-title">📅 Proyeksi Jadwal Permintaan Multi-Hari</div>',
            unsafe_allow_html=True,
        )

        ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1.2, 2, 1])
        with ctrl_col1:
            horizon_days = st.slider(
                "Horizon Prediksi (Hari):",
                min_value=7,
                max_value=30,
                value=14,
                step=1,
            )
        with ctrl_col2:
            event_weekdays = st.multiselect(
                "Jadwal Event Rutin:",
                options=[
                    "Senin",
                    "Selasa",
                    "Rabu",
                    "Kamis",
                    "Jumat",
                    "Sabtu",
                    "Minggu",
                ],
                default=["Sabtu"],
            )

        last_date = daily_hist["Tanggal"].max()
        rolling_7 = float(daily_hist["Total_Cup"].tail(7).mean())
        last_cup = float(daily_hist["Total_Cup"].iloc[-1])

        forecast_rows = []
        for step in range(1, horizon_days + 1):
            next_dt = last_date + pd.Timedelta(days=step)
            d_idx = next_dt.dayofweek
            h_nama = hari_map[d_idx]
            is_s = int(d_idx == 5)
            is_w = int(d_idx in [5, 6])
            is_p = int(next_dt.day in [25, 26, 27, 28, 29, 30, 31, 1, 2, 3, 4, 5])
            evt_flag = int(h_nama in event_weekdays)

            X_step = pd.DataFrame(
                [
                    {
                        "DayOfWeek": d_idx,
                        "Is_Saturday": is_s,
                        "Is_Weekend": is_w,
                        "Is_Payday": is_p,
                        "Ada_Event": evt_flag,
                        "Lag_1_Cup": last_cup,
                        "Rolling_7_Cup": rolling_7,
                    }
                ]
            )
            p_cup = max(1, round(float(model.predict(X_step)[0])))
            p_omset = int(round(p_cup * sim_avg_price, -2))
            last_cup = float(p_cup)

            forecast_rows.append(
                {
                    "Tanggal": next_dt.strftime("%Y-%m-%d"),
                    "Hari": h_nama,
                    "Kategori_Hari": "Weekend" if is_w else "Weekday",
                    "Jadwal_Event": "Ya" if evt_flag else "Tidak",
                    "Prediksi_Cup": p_cup,
                    "Proyeksi_Omset_Rp": p_omset,
                    "Kebutuhan_Kopi_Kg": round((p_cup * 18) / 1000, 2),
                    "Rekomendasi_Barista": "3 Barista" if p_cup >= 60 else "2 Barista",
                }
            )

        df_forecast = pd.DataFrame(forecast_rows)

        with ctrl_col3:
            st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)
            csv_export = df_forecast.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Unduh Jadwal (.csv)",
                data=csv_export,
                file_name=f"jadwal_proyeksi_himar_{horizon_days}hari.csv",
                mime="text/csv",
                use_container_width=True,
            )

        fc_left, fc_right = st.columns([1.35, 1])
        with fc_left:
            fig_fc = px.bar(
                df_forecast,
                x="Tanggal",
                y="Prediksi_Cup",
                color="Kategori_Hari",
                text="Prediksi_Cup",
                hover_data=["Hari", "Jadwal_Event", "Proyeksi_Omset_Rp"],
                labels={"Prediksi_Cup": "Pesanan (Cup)", "Tanggal": ""},
                color_discrete_map={"Weekday": "#7F5539", "Weekend": "#D67D29"},
            )
            fig_fc.update_traces(
                textposition="outside",
                textfont=dict(color="#4A2C18", size=9.5),
                marker_line_width=0,
            )
            fig_fc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", color="#4A2C18", size=10),
                xaxis=dict(showgrid=False, title=None),
                yaxis=dict(
                    gridcolor="rgba(229, 213, 195, 0.55)",
                    zeroline=False,
                    range=[0, df_forecast["Prediksi_Cup"].max() * 1.2],
                ),
                margin=dict(l=2, r=2, t=4, b=2),
                height=185,
            )
            st.plotly_chart(
                fig_fc, use_container_width=True, config={"displayModeBar": False}
            )

        with fc_right:
            st.dataframe(
                df_forecast[
                    [
                        "Tanggal",
                        "Hari",
                        "Prediksi_Cup",
                        "Proyeksi_Omset_Rp",
                        "Rekomendasi_Barista",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                height=185,
            )
