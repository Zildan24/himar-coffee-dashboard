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


bg_dashboard_b64 = get_base64_image("background dashboard himar.png")
bg_sidebar_b64 = get_base64_image("background sidebar himar.png")
logo_himar_b64 = get_base64_image("logo himar.png")

if bg_dashboard_b64:
    st_app_bg_css = f"""
    .stApp {{
        background-color: #F6EDE3;
        background-image:
            linear-gradient(rgba(246, 237, 227, 0.20), rgba(246, 237, 227, 0.20)),
            url("data:image/png;base64,{bg_dashboard_b64}");
        background-size: 100% 100%;
        background-position: center center;
        background-repeat: no-repeat;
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

if bg_sidebar_b64:
    st_sidebar_bg_css = f"""
    section[data-testid="stSidebar"] {{
        background-color: #361E10 !important;
        background-image: url("data:image/png;base64,{bg_sidebar_b64}") !important;
        background-size: 100% 100% !important;
        background-position: center center !important;
        background-repeat: no-repeat !important;
        border-right: 1px solid rgba(229, 178, 128, 0.22) !important;
        box-shadow: 4px 0 20px rgba(24, 12, 4, 0.30) !important;
    }}
    """
else:
    st_sidebar_bg_css = """
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #3D2312 0%, #2A160A 100%) !important;
        border-right: 1px solid rgba(229, 178, 128, 0.22) !important;
        box-shadow: 4px 0 20px rgba(24, 12, 4, 0.30) !important;
    }
    """

# ==============================================================================
# CUSTOM CSS — HEADER DI ATAS, NAVBAR DI BAWAH, SIDEBAR & FILTER SUPER RAPI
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

/* Header transparan; kontrol sidebar tetap dapat diklik. */
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 0 !important;
    min-height: 0 !important;
    overflow: visible !important;
    pointer-events: none !important;
}}
header[data-testid="stHeader"] [data-testid="stToolbar"],
header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"],
header[data-testid="stHeader"] [data-testid="collapsedControl"],
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    pointer-events: auto !important;
    visibility: visible !important;
}}

/* FIX UTAMA:
   Sebagian versi Streamlit memberi aria-label langsung pada BUTTON.
   Tombol tersebut harus fixed secara langsung, bukan relative.
   top 46px menyamakan garis tengah tombol dengan logo pada header. */
button[aria-label="Open sidebar"],
button[aria-label="Close sidebar"],
button[title="Open sidebar"],
button[title="Close sidebar"] {{
    position: fixed !important;
    top: 46px !important;
    left: 16px !important;
    right: auto !important;
    bottom: auto !important;
    transform: none !important;
    z-index: 10050 !important;
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    height: 36px !important;
    min-height: 36px !important;
    max-height: 36px !important;
    padding: 0 !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #EFE2D2 !important;
    border: 1px solid #E5D5C3 !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 7px rgba(74, 44, 24, .16) !important;
    color: transparent !important;
    font-size: 0 !important;
    cursor: pointer !important;
}}

/* Fallback untuk versi Streamlit yang memakai wrapper terpisah. */
[data-testid="stSidebarCollapsedControl"],
[data-testid="collapsedControl"] {{
    position: fixed !important;
    top: 46px !important;
    left: 16px !important;
    right: auto !important;
    bottom: auto !important;
    transform: none !important;
    z-index: 10050 !important;
    width: 36px !important;
    height: 36px !important;
    overflow: visible !important;
}}
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="collapsedControl"] button {{
    position: relative !important;
    width: 36px !important;
    min-width: 36px !important;
    max-width: 36px !important;
    height: 36px !important;
    min-height: 36px !important;
    max-height: 36px !important;
    padding: 0 !important;
    margin: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    background: #EFE2D2 !important;
    border: 1px solid #E5D5C3 !important;
    border-radius: 9px !important;
    box-shadow: 0 2px 7px rgba(74, 44, 24, .16) !important;
    color: transparent !important;
    font-size: 0 !important;
    cursor: pointer !important;
}}

/* Hilangkan chevron bawaan. */
button[aria-label="Open sidebar"] svg,
button[aria-label="Close sidebar"] svg,
button[title="Open sidebar"] svg,
button[title="Close sidebar"] svg,
[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="collapsedControl"] svg {{
    display: none !important;
    visibility: hidden !important;
}}

/* Hamburger tiga garis pada tombol. */
button[aria-label="Open sidebar"]::before,
button[aria-label="Close sidebar"]::before,
button[title="Open sidebar"]::before,
button[title="Close sidebar"]::before,
[data-testid="stSidebarCollapsedControl"] button::before,
[data-testid="collapsedControl"] button::before {{
    content: "" !important;
    display: block !important;
    position: absolute !important;
    width: 17px !important;
    height: 2px !important;
    left: 50% !important;
    top: 50% !important;
    transform: translate(-50%, -50%) !important;
    border-radius: 2px !important;
    background: #4A2C18 !important;
    box-shadow: 0 -6px 0 #4A2C18, 0 6px 0 #4A2C18 !important;
    opacity: 1 !important;
    pointer-events: none !important;
}}

/* Sembunyikan menu titik tiga & tombol Deploy/Fork di kanan atas */
#MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stMainMenu"] {{
    display: none !important;
}}

/* Latar belakang utama */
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

/* =====================================================================
   SIDEBAR HIMAR COFFEE — LAYOUT STABIL, TANPA OVERLAP
   ===================================================================== */
{st_sidebar_bg_css}
section[data-testid="stSidebar"] > div:first-child {{ background: transparent !important; }}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] {{
    padding: .45rem .7rem .2rem .7rem !important;
    min-height: 2rem !important;
    height: auto !important;
    margin: 0 !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarHeader"] button svg {{
    color: #F5E6D3 !important; fill: #F5E6D3 !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
    padding: .45rem .85rem 1.2rem .85rem !important;
}}
/* Jangan paksa tinggi atau margin global pada widget Streamlit. */
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {{
    gap: .85rem !important;
}}
section[data-testid="stSidebar"] .stElementContainer,
section[data-testid="stSidebar"] div[data-testid="element-container"] {{
    margin: 0 0 5px 0 !important;
    min-width: 0 !important;
}}
/* Jarak ekstra antar label dan kontrol agar filter tidak terlihat menempel. */
section[data-testid="stSidebar"] .field-icon-label {{
    margin: 9px 0 7px !important;
}}
section[data-testid="stSidebar"] [data-testid="stSelectbox"],
section[data-testid="stSidebar"] [data-testid="stDateInput"],
section[data-testid="stSidebar"] [data-testid="stPopover"] {{
    margin-top: 3px !important;
    margin-bottom: 10px !important;
}}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {{
    color: #F8EDE0 !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
}}
section[data-testid="stSidebar"] [data-testid="stIconMaterial"],
section[data-testid="stSidebar"] .material-symbols-rounded,
section[data-testid="stSidebar"] .material-icons {{
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
}}
.sidebar-hero-brand {{ display:flex; align-items:center; gap:12px; padding:5px 3px 8px; }}
.sidebar-hero-icon {{
    width:48px; height:48px; border-radius:14px;
    background:linear-gradient(145deg,#C78343,#75421F);
    border:1px solid rgba(245,214,180,.42); display:flex;
    align-items:center; justify-content:center; flex-shrink:0;
    box-shadow:0 5px 14px rgba(20,10,4,.28);
}}
.sidebar-hero-icon .himar-logo-image,
.brand-logo-sm .himar-logo-image {{
    width: 100% !important;
    height: 100% !important;
    max-width: 100% !important;
    max-height: 100% !important;
    object-fit: contain !important;
    display: block !important;
    flex: 1 1 auto !important;
    border-radius: inherit !important;
}}
.sidebar-hero-title {{ font-size:16px; font-weight:800; color:#FFF9F2 !important; letter-spacing:.45px; line-height:1.25; }}
.sidebar-hero-sub {{ font-size:11px; color:#E3CEB9 !important; margin-top:4px; }}
.bean-divider {{ display:flex; align-items:center; gap:10px; padding:2px 0; margin:1px 0; }}
.bean-divider::before,.bean-divider::after {{ content:""; flex:1; height:1px; background:rgba(235,198,160,.28); }}
/* Card khusus sidebar saja. Tidak menyentuh container pada halaman utama. */
section[data-testid="stSidebar"] div[data-testid="stVerticalBlockBorderWrapper"] {{
    background:rgba(43,23,12,.76) !important;
    border:1px solid rgba(235,198,160,.32) !important;
    border-radius:15px !important;
    padding:16px 15px 17px !important;
    box-shadow:0 5px 16px rgba(15,7,2,.20) !important;
    backdrop-filter:blur(5px);
}}
.sb-card-header {{ display:flex; align-items:center; justify-content:space-between; gap:8px; padding-bottom:9px; margin-bottom:7px; border-bottom:1px solid rgba(235,198,160,.20); }}
.sb-card-title {{ display:flex; align-items:center; gap:8px; font-size:11px; font-weight:800; letter-spacing:.65px; color:#F7E8D6 !important; }}
.field-icon-label {{
    display:flex; align-items:center; gap:7px; font-size:12px;
    font-weight:700; color:#F5E6D3 !important;
    margin:8px 0 6px; line-height:1.45;
}}
/* Radio: biarkan tinggi mengikuti teks yang membungkus. */
section[data-testid="stSidebar"] div[role="radiogroup"] {{
    display:flex; flex-direction:column; gap:8px !important;
    padding:2px 0 !important; background:transparent !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label {{
    display:flex !important; align-items:flex-start !important;
    gap:9px !important; padding:5px 7px !important;
    border-radius:9px !important; line-height:1.4 !important;
    white-space:normal !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
    font-size:12px !important; line-height:1.4 !important;
    white-space:normal !important; margin:0 !important;
}}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{ background:rgba(214,125,41,.14) !important; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] {{ background:rgba(214,125,41,.12) !important; }}
/* Input dan select: tinggi minimum, bukan height tetap yang memotong konten. */
section[data-testid="stSidebar"] div[data-baseweb="select"] > div,
section[data-testid="stSidebar"] div[data-baseweb="input"] > div,
section[data-testid="stSidebar"] div[data-baseweb="base-input"] > div,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button {{
    min-height:42px !important; height:auto !important;
    background:#F7EFE6 !important; border:1px solid #D9B995 !important;
    border-radius:10px !important; box-shadow:none !important;
}}
section[data-testid="stSidebar"] div[data-baseweb="select"] span,
section[data-testid="stSidebar"] div[data-baseweb="input"] input,
section[data-testid="stSidebar"] div[data-baseweb="base-input"] input,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button *,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button p,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button span,
section[data-testid="stSidebar"] [data-testid="stPopover"] > button div {{
    color:#432716 !important;
    -webkit-text-fill-color:#432716 !important;
    opacity:1 !important;
    font-size:12px !important;
    line-height:1.4 !important;
}}
/* Placeholder dan teks tombol popover memakai warna yang sama dengan selectbox/date input. */
section[data-testid="stSidebar"] [data-testid="stPopover"] > button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stPopover"] > button [data-testid="stMarkdownContainer"] * {{
    color:#432716 !important;
    -webkit-text-fill-color:#432716 !important;
}}
section[data-testid="stSidebar"] [data-testid="stPopover"] > button {{
    width:100% !important; padding:7px 11px !important;
}}
section[data-testid="stSidebar"] [data-testid="stPopover"] > button > div {{
    width:100% !important; display:flex !important;
    justify-content:space-between !important; align-items:center !important;
}}
section[data-testid="stSidebar"] [data-testid="stSelectbox"] svg,
section[data-testid="stSidebar"] [data-testid="stDateInput"] svg,
section[data-testid="stSidebar"] [data-testid="stPopover"] svg {{ color:#87552F !important; fill:#87552F !important; }}
/* Uploader: jangan menyembunyikan child container Streamlit. */
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
    background:rgba(42,22,10,.55) !important;
    border:1.5px dashed rgba(235,198,160,.48) !important;
    border-radius:12px !important; padding:12px !important;
    min-height:104px !important;
}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {{
    background:linear-gradient(180deg,#E4B477,#C98237) !important;
    color:#2A1508 !important; border:0 !important;
    border-radius:9px !important; font-weight:800 !important;
}}
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] small,
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] span {{ color:#F8EDE0 !important; }}
section[data-testid="stSidebar"] [data-testid="stPopoverBody"] {{
    background:#3B2010 !important; border:1px solid rgba(235,198,160,.38) !important;
    border-radius:12px !important; padding:10px 12px !important;
}}
section[data-testid="stSidebar"] [data-testid="stPopoverBody"] label p {{ color:#FFF7EE !important; font-size:12px !important; }}

/* ==========================================================================
   STYLING HALAMAN UTAMA (HEADER, TABS, KPI & KARTU GRAFIK)
   ========================================================================== */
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

/* Container Kartu Grafik di Halaman Utama */
.main div[data-testid="stVerticalBlockBorderWrapper"] {{
    background-color: rgba(253, 249, 244, 0.94);
    border: 1px solid var(--border-latte) !important;
    border-radius: 14px !important;
    padding: 7px 12px !important;
    box-shadow: 0 2px 8px rgba(74, 44, 24, 0.05);
    backdrop-filter: blur(4px);
}}

.section-title-icon {{
    width: 1.05em;
    height: 1.05em;
    min-width: 1.05em;
    display: inline-block;
    vertical-align: -0.16em;
    color: #A66B37;
    fill: none;
    stroke: currentColor;
    stroke-width: 1.8;
    stroke-linecap: round;
    stroke-linejoin: round;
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

/* FINAL FIX V4: warna teks tombol popover kategori dan kanal.
   CSS ini berada di dalam f-string Python, sehingga kurung kurawal digandakan. */
section[data-testid="stSidebar"] [data-testid="stPopover"] button,
section[data-testid="stSidebar"] [data-testid="stPopover"] button *,
section[data-testid="stSidebar"] [data-testid="stPopoverButton"],
section[data-testid="stSidebar"] [data-testid="stPopoverButton"] *,
section[data-testid="stSidebar"] button[data-testid="stPopoverButton"],
section[data-testid="stSidebar"] button[data-testid="stPopoverButton"] * {{
    color: #432716 !important;
    -webkit-text-fill-color: #432716 !important;
    opacity: 1 !important;
    text-shadow: none !important;
}}
section[data-testid="stSidebar"] [data-testid="stPopover"] button p,
section[data-testid="stSidebar"] [data-testid="stPopover"] button span,
section[data-testid="stSidebar"] [data-testid="stPopover"] button div,
section[data-testid="stSidebar"] [data-testid="stPopover"] button [data-testid="stMarkdownContainer"],
section[data-testid="stSidebar"] [data-testid="stPopover"] button [data-testid="stMarkdownContainer"] * {{
    color: #432716 !important;
    -webkit-text-fill-color: #432716 !important;
    opacity: 1 !important;
    font-weight: 500 !important;
}}
section[data-testid="stSidebar"] [data-testid="stPopover"] button svg,
section[data-testid="stSidebar"] [data-testid="stPopoverButton"] svg {{
    color: #87552F !important;
    fill: #87552F !important;
    stroke: #87552F !important;
}}

</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# IKON SVG RINGKAS (SATU BARIS PADAT AGAR TIDAK TERBACA SEBAGAI CODE BLOCK)
# ==============================================================================
SVG_LOGO_CUP = '<svg width="21" height="21" viewBox="0 0 24 24" fill="none" stroke="#FFF9F2" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/><line x1="6" y1="2" x2="6" y2="4"/><line x1="10" y1="2" x2="10" y2="4"/><line x1="14" y1="2" x2="14" y2="4"/></svg>'

# Logo asli Himar Coffee, dengan ukuran visual sama seperti ikon cangkir lama.
LOGO_HIMAR = (
    f'<img src="data:image/png;base64,{logo_himar_b64}" '
    'alt="Logo Himar Coffee" class="himar-logo-image">'
    if logo_himar_b64 else SVG_LOGO_CUP
)

SVG_BEAN = '<svg width="14" height="14" viewBox="0 0 24 24" fill="#D4A77A"><ellipse cx="12" cy="12" rx="7" ry="10" transform="rotate(25 12 12)"/><path d="M9 5c2 4 2 10 0 14" stroke="#361E10" stroke-width="1.8" fill="none" stroke-linecap="round"/></svg>'

SVG_FOLDER_MINI = '<svg width="14" height="14" viewBox="0 0 24 24" fill="#E5C4A1"><path d="M10 4H4c-1.1 0-2 .9-2 2v12c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2h-8l-2-2z"/></svg>'

SVG_FILTER_MINI = '<svg width="14" height="14" viewBox="0 0 24 24" fill="#E5C4A1"><path d="M3 4h18l-7 8v6l-4 2v-8L3 4z"/></svg>'

SVG_CHEVRON_UP = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#E5C4A1" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="18 15 12 9 6 15"/></svg>'

SVG_UPLOAD_CLOUD = '<svg width="15" height="15" viewBox="0 0 24 24" fill="#E5C4A1"><path d="M19.35 10.04A7.49 7.49 0 0 0 12 4C9.11 4 6.6 5.64 5.35 8.04A5.994 5.994 0 0 0 0 14c0 3.31 2.69 6 6 6h13c2.76 0 5-2.24 5-5 0-2.64-2.05-4.78-4.65-4.96zM14 13v4h-4v-4H7l5-5 5 5h-3z"/></svg>'

SVG_CAL_MINI = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#E5C4A1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>'

SVG_CLOCK_MINI = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#E5C4A1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>'

SVG_GRID_MINI = '<svg width="13" height="13" viewBox="0 0 24 24" fill="#E5C4A1"><rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/></svg>'

SVG_STORE_MINI = '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#E5C4A1" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>'

SVG_KPI_CUP = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 8h1a4 4 0 1 1 0 8h-1"/><path d="M3 8h14v9a4 4 0 0 1-4 4H7a4 4 0 0 1-4-4Z"/></svg>'

SVG_KPI_COIN = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M14.8 9A2 2 0 0 0 13 8h-2a2 2 0 0 0 0 4h2a2 2 0 0 1 0 4h-2a2 2 0 0 1-1.8-1"/><path d="M12 6v2m0 8v2"/></svg>'

SVG_KPI_CAL = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>'

SVG_KPI_TAG = '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#4A2C18" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.59 13.41l-7.17 7.17a2 2 0 0 1-2.83 0L2 12V2h10l8.59 8.59a2 2 0 0 1 0 2.82z"/><line x1="7" y1="7" x2="7.01" y2="7"/></svg>'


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
# SIDEBAR: SUMBER DATA & FILTER
# ==============================================================================
st.sidebar.markdown(
    f'<div class="sidebar-hero-brand"><div class="sidebar-hero-icon">{LOGO_HIMAR}</div><div><div class="sidebar-hero-title">HIMAR COFFEE</div><div class="sidebar-hero-sub">Garut · Coffee &amp; Community</div></div></div><div class="bean-divider">{SVG_BEAN}</div>',
    unsafe_allow_html=True,
)

# Kartu sumber data
with st.sidebar.container(border=True):
    st.markdown(
        f'<div class="sb-card-header"><div class="sb-card-title">{SVG_FOLDER_MINI}<span>SUMBER DATA PENJUALAN</span></div></div>',
        unsafe_allow_html=True,
    )
    data_source_mode = st.radio(
        "Pilih Sumber Data:",
        [
            "Data Utama Himar Coffee",
            "Unggah Laporan POS Baru (.xlsx / .csv)",
            "Koneksi Google Sheets / URL CSV",
        ],
        label_visibility="collapsed",
    )

    # Kontrol tambahan tetap berada di dalam kartu yang sama.
    uploaded_file = None
    remote_url = ""
    if data_source_mode == "Unggah Laporan POS Baru (.xlsx / .csv)":
        st.markdown(
            f'<div class="field-icon-label">{SVG_UPLOAD_CLOUD}<span>Unggah File Penjualan</span></div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Unggah File Penjualan:",
            type=["xlsx", "csv"],
            label_visibility="collapsed",
            key="himar_pos_uploader",
        )
    elif data_source_mode == "Koneksi Google Sheets / URL CSV":
        st.markdown(
            f'<div class="field-icon-label">{SVG_UPLOAD_CLOUD}<span>URL Google Sheets / CSV</span></div>',
            unsafe_allow_html=True,
        )
        remote_url = st.text_input(
            "URL CSV:",
            placeholder="Tempel URL Google Sheets / CSV di sini",
            label_visibility="collapsed",
            key="himar_remote_csv_url",
        )

bundle = {}
if data_source_mode == "Unggah Laporan POS Baru (.xlsx / .csv)":
    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(".csv"):
            bundle["Transaksi"] = pd.read_csv(uploaded_file)
        else:
            bundle = load_excel_bundle(uploaded_file)
        st.sidebar.success(f"Data diperbarui: {uploaded_file.name}")
    else:
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
elif data_source_mode == "Koneksi Google Sheets / URL CSV":
    if remote_url.strip():
        try:
            bundle["Transaksi"] = pd.read_csv(remote_url.strip())
            st.sidebar.success("Berhasil terhubung ke sumber data.")
        except Exception as e:
            st.sidebar.error(f"Gagal memuat URL: {e}")
            bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
    else:
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
else:
    bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")

df_trx = preprocess_transactions(bundle["Transaksi"])

st.sidebar.markdown(f'<div class="bean-divider">{SVG_BEAN}</div>', unsafe_allow_html=True)

# Kartu filter tampilan
with st.sidebar.container(border=True):
    st.markdown(
        f'<div class="sb-card-header"><div class="sb-card-title">{SVG_FILTER_MINI}<span>FILTER TAMPILAN</span></div></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="field-icon-label">{SVG_CAL_MINI}<span>Cakupan Data</span></div>',
        unsafe_allow_html=True,
    )
    cakupan_data = st.selectbox(
        "Cakupan Data:",
        [
            "Semua Data (Juli–Desember 2026)",
            "Data Kasir POS Riil (Oktober 2026)",
        ],
        label_visibility="collapsed",
        key="himar_data_scope",
    )

    if cakupan_data == "Data Kasir POS Riil (Oktober 2026)" and (
        "DATA_RIIL_POS" in df_trx["Label_Data"].values
    ):
        df_scope = df_trx[df_trx["Label_Data"] == "DATA_RIIL_POS"].copy()
    else:
        df_scope = df_trx.copy()

    min_date = df_scope["Tanggal"].min().date()
    max_date = df_scope["Tanggal"].max().date()

    st.markdown(
        f'<div class="field-icon-label">{SVG_CLOCK_MINI}<span>Rentang Tanggal</span></div>',
        unsafe_allow_html=True,
    )
    date_range = st.date_input(
        "Rentang Tanggal:",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
        label_visibility="collapsed",
        key="himar_date_range",
    )

    kategori_options = sorted(df_scope["Nama_Kategori"].dropna().unique().tolist())
    st.markdown(
        f'<div class="field-icon-label">{SVG_GRID_MINI}<span>Kategori Menu</span></div>',
        unsafe_allow_html=True,
    )
    selected_kategori = []
    with st.popover("Pilih kategori menu", use_container_width=True):
        for kat in kategori_options:
            if st.checkbox(kat, value=True, key=f"chk_kat_{kat}"):
                selected_kategori.append(kat)

    kanal_options = sorted(df_scope["Kanal_Penjualan"].dropna().unique().tolist())
    st.markdown(
        f'<div class="field-icon-label">{SVG_STORE_MINI}<span>Kanal Penjualan</span></div>',
        unsafe_allow_html=True,
    )
    selected_kanal = []
    with st.popover("Pilih kanal penjualan", use_container_width=True):
        for knl in kanal_options:
            if st.checkbox(knl, value=True, key=f"chk_knl_{knl}"):
                selected_kanal.append(knl)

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
    st.warning("Data kosong untuk kombinasi filter ini. Silakan centang minimal 1 kategori/kanal di sidebar.")
    st.stop()


# ==============================================================================
# HEADER BRAND DI ATAS, NAVIGATOR DI BAWAH HEADER
# ==============================================================================
st.markdown(
    f'<div class="brand-inline-bar"><div class="brand-logo-sm">{LOGO_HIMAR}</div><span class="brand-title-sm">Himar Coffee Garut</span><span class="brand-divider-dot">•</span><span class="brand-subtitle-inline">Dasbor Analitik & Prediksi Penjualan</span></div>',
    unsafe_allow_html=True,
)

def section_icon_svg(icon_name: str) -> str:
    """Ikon garis bergaya Lucide untuk judul bagian dashboard."""
    paths = {
        "trend": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-5 5"/><path d="M15 9h4V5"/>',
        "trophy": '<path d="M8 21h8"/><path d="M12 17v4"/><path d="M7 4h10v5a5 5 0 0 1-10 0V4Z"/><path d="M7 6H4v2a4 4 0 0 0 4 4"/><path d="M17 6h3v2a4 4 0 0 1-4 4"/>',
        "calendar": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/>',
        "sliders": '<path d="M4 21v-7m0-4V3m8 18v-9m0-4V3m8 18v-5m0-4V3"/><path d="M2 14h4m4-6h4m4 8h4"/>',
        "calendar-days": '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M16 3v4M8 3v4M3 10h18"/><path d="M8 14h.01M12 14h.01M16 14h.01M8 17h.01M12 17h.01"/>',
    }
    path = paths.get(icon_name, paths["trend"])
    return (
        '<svg class="section-title-icon" viewBox="0 0 24 24" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'{path}</svg>'
    )


tab_bisnis, tab_prediksi = st.tabs(
    [":material/analytics: Ringkasan Bisnis & Tren", ":material/auto_awesome: Simulasi & Prediksi Permintaan"]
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
            f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_CUP}</div><div class="kpi-text-wrap"><div class="kpi-label">Total Penjualan</div><div class="kpi-value">{total_cup:,} Cup</div></div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_COIN}</div><div class="kpi-text-wrap"><div class="kpi-label">Pendapatan Bersih</div><div class="kpi-value">Rp {total_omset:,.0f}</div></div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_CAL}</div><div class="kpi-text-wrap"><div class="kpi-label">Rata-Rata Harian</div><div class="kpi-value">{avg_daily_cup:.1f} Cup / Hari</div></div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_TAG}</div><div class="kpi-text-wrap"><div class="kpi-label">Rata-Rata Per Struk</div><div class="kpi-value">Rp {avg_order_val:,.0f}</div></div></div>',
            unsafe_allow_html=True,
        )

    # KARTU GRAFIK TREN PENJUALAN HARIAN
    with st.container(border=True):
        st.markdown(
            f'<div class="section-card-title">{section_icon_svg("trend")}<span>Tren Penjualan Harian &amp; Momen Event Komunitas</span></div>',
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
                f'<div class="section-card-title">{section_icon_svg("trophy")}<span>Top 10 Menu Terlaris</span></div>',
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
                f'<div class="section-card-title">{section_icon_svg("trend")}<span>Rata-Rata Penjualan per Hari</span></div>',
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
            f'<div class="section-card-title">{section_icon_svg("sliders")}<span>Simulator Skenario Operasional Harian</span></div>',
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
                f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_CUP}</div><div class="kpi-text-wrap"><div class="kpi-label">Estimasi ({hari_map[dow]})</div><div class="kpi-value">{adjusted_cup} Cup</div></div></div>',
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_COIN}</div><div class="kpi-text-wrap"><div class="kpi-label">Proyeksi Omset</div><div class="kpi-value">Rp {est_omset:,.0f}</div></div></div>',
                unsafe_allow_html=True,
            )
        with r3:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_CAL}</div><div class="kpi-text-wrap"><div class="kpi-label">Rekomendasi Shift</div><div class="kpi-value" style="font-size:15px;">{rekomendasi_staf}</div></div></div>',
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                f'<div class="kpi-card"><div class="kpi-icon-circle">{SVG_KPI_TAG}</div><div class="kpi-text-wrap"><div class="kpi-label">Kebutuhan Bahan</div><div class="kpi-value" style="font-size:15px;">{kebutuhan_kopi_kg:.2f} kg Kopi</div><div class="kpi-sub">{kebutuhan_susu_liter:.1f} L Susu • {adjusted_cup} Cup</div></div></div>',
                unsafe_allow_html=True,
            )

    with st.container(border=True):
        st.markdown(
            f'<div class="section-card-title">{section_icon_svg("calendar-days")}<span>Proyeksi Jadwal Permintaan Multi-Hari</span></div>',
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
                label="Unduh Jadwal (.csv)",
                icon=":material/download:",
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
