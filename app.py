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
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CUSTOM CSS — TEMA COFFEE WARM CREAM & ESPRESSO (SESUAI REFERENSI VISUAL)
# ==============================================================================
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-cream: #F6EDE3;
    --bg-card: #FDF9F4;
    --bg-icon: #EFE2D2;
    --espresso: #4A2C18;
    --espresso-dark: #361F10;
    --caramel: #D67D29;
    --latte-text: #7A5C48;
    --border-latte: #E5D5C3;
}

/* Latar belakang utama dengan aksen gelombang lembut */
.stApp {
    background-color: var(--bg-cream);
    background-image: 
        radial-gradient(ellipse at 78% -10%, rgba(214, 179, 142, 0.42) 0%, transparent 55%),
        radial-gradient(ellipse at 18% 5%, rgba(232, 211, 188, 0.55) 0%, transparent 45%);
    font-family: 'Plus Jakarta Sans', sans-serif;
    color: var(--espresso);
}

/* Sidebar tema Espresso Dark Brown */
section[data-testid="stSidebar"] {
    background-color: var(--espresso);
    border-right: 1px solid #3A2111;
}
section[data-testid="stSidebar"] * {
    color: #F7EFE6 !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div,
section[data-testid="stSidebar"] .stMultiSelect > div > div,
section[data-testid="stSidebar"] .stDateInput > div > div,
section[data-testid="stSidebar"] .stTextInput > div > div {
    background-color: #5C3820 !important;
    border: 1px solid #7A4E30 !important;
    color: #FDF9F4 !important;
    border-radius: 10px !important;
}
section[data-testid="stSidebar"] span[data-baseweb="tag"] {
    background-color: var(--caramel) !important;
    color: #FFFFFF !important;
}

/* Header Utama */
.brand-header {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 8px 0 18px 0;
}
.brand-logo-circle {
    width: 68px;
    height: 68px;
    border-radius: 50%;
    background: linear-gradient(145deg, #56341D, #3B2211);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 32px;
    box-shadow: 0 6px 16px rgba(74, 44, 24, 0.22);
    flex-shrink: 0;
}
.brand-title {
    font-size: 34px;
    font-weight: 800;
    color: var(--espresso);
    line-height: 1.15;
    margin: 0;
    letter-spacing: -0.5px;
}
.brand-subtitle {
    font-size: 16px;
    font-weight: 500;
    color: var(--latte-text);
    margin: 4px 0 0 0;
}

/* Kartu KPI Bergaya Referensi */
.kpi-card {
    background-color: var(--bg-card);
    border: 1px solid var(--border-latte);
    border-radius: 18px;
    padding: 18px 20px;
    display: flex;
    align-items: center;
    gap: 16px;
    box-shadow: 0 4px 14px rgba(74, 44, 24, 0.05);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
    height: 100%;
}
.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(74, 44, 24, 0.09);
}
.kpi-icon-circle {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    background-color: var(--bg-icon);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    flex-shrink: 0;
}
.kpi-label {
    font-size: 13px;
    font-weight: 600;
    color: var(--latte-text);
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 23px;
    font-weight: 800;
    color: var(--espresso);
    line-height: 1.2;
}
.kpi-sub {
    font-size: 11.5px;
    color: #9A7B65;
    margin-top: 2px;
}

/* Container Kartu Grafik & Konten */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-card);
    border: 1px solid var(--border-latte) !important;
    border-radius: 18px !important;
    padding: 14px 18px !important;
    box-shadow: 0 4px 14px rgba(74, 44, 24, 0.05);
}

.section-card-title {
    font-size: 17px;
    font-weight: 700;
    color: var(--espresso);
    margin-bottom: 6px;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* Styling Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    background-color: rgba(239, 226, 210, 0.65);
    padding: 6px;
    border-radius: 14px;
    border: 1px solid var(--border-latte);
    width: fit-content;
    margin-bottom: 14px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 20px;
    font-weight: 700;
    color: var(--latte-text);
    background-color: transparent;
}
.stTabs [aria-selected="true"] {
    background-color: var(--espresso) !important;
    color: #FDF9F4 !important;
}

/* Banner Insight */
.coffee-insight-banner {
    background: linear-gradient(90deg, #EFE2D2 0%, #F9F2EA 100%);
    border-left: 5px solid var(--caramel);
    border-radius: 12px;
    padding: 14px 18px;
    color: var(--espresso);
    font-size: 14.5px;
    margin-top: 10px;
}

/* Tombol Download */
.stDownloadButton > button {
    background-color: var(--espresso) !important;
    color: #FDF9F4 !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 0.55rem 1.2rem !important;
}
.stDownloadButton > button:hover {
    background-color: var(--caramel) !important;
    color: #FFFFFF !important;
}
</style>
""",
    unsafe_allow_html=True,
)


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
    """
    <div style="text-align:center; padding: 10px 0 18px 0; border-bottom: 1px solid rgba(255,255,255,0.15); margin-bottom: 16px;">
        <div style="font-size: 38px; margin-bottom: 4px;">☕</div>
        <div style="font-size: 18px; font-weight: 800; letter-spacing: 0.3px;">HIMAR COFFEE</div>
        <div style="font-size: 12px; opacity: 0.8;">Garut • Coffee & Community</div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.subheader("📂 Sumber Data Penjualan")
data_source_mode = st.sidebar.radio(
    "Pilih Sumber Data:",
    [
        "Data Utama Himar Coffee",
        "Unggah Laporan POS Baru (.xlsx / .csv)",
        "Koneksi Google Sheets / URL CSV",
    ],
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

st.sidebar.subheader("🎛️ Filter Tampilan")
cakupan_data = st.sidebar.selectbox(
    "Cakupan Data:",
    [
        "Semua Data Penjualan (Juli–Desember 2026)",
        "Hanya Data Kasir POS Riil (Oktober 2026)",
    ],
)

if cakupan_data == "Hanya Data Kasir POS Riil (Oktober 2026)" and (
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
# HEADER BRAND UTAMA (SESUAI REFERENSI VISUAL)
# ==============================================================================
st.markdown(
    """
    <div class="brand-header">
        <div class="brand-logo-circle">☕</div>
        <div>
            <h1 class="brand-title">Himar Coffee Garut</h1>
            <p class="brand-subtitle">Dasbor Analitik & Prediksi Penjualan</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_bisnis, tab_prediksi = st.tabs(
    ["📊 Ringkasan Bisnis & Tren", "🔮 Simulasi & Prediksi Permintaan"]
)


# ==============================================================================
# TAB 1: RINGKASAN BISNIS & ANALISIS OPERASIONAL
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

    # 4 KARTU KPI DENGAN IKON BULAT
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon-circle">🥤</div>
                <div>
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
                <div class="kpi-icon-circle">🪙</div>
                <div>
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
                <div class="kpi-icon-circle">📅</div>
                <div>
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
                <div class="kpi-icon-circle">🧾</div>
                <div>
                    <div class="kpi-label">Rata-Rata Per Struk</div>
                    <div class="kpi-value">Rp {avg_order_val:,.0f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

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
                "Cup": "Jumlah Penjualan (Cup)",
                "Tanggal": "Tanggal",
                "Tipe_Hari": "Kategori Hari",
            },
            color_discrete_map={"Weekday": "#5C4033", "Weekend": "#D67D29"},
        )
        fig_trend.update_traces(
            line=dict(width=2.5),
            marker=dict(size=6, line=dict(width=1.2, color="#FDF9F4")),
        )
        event_days = daily_agg[daily_agg["Ada_Event"] == "Ya"]
        if not event_days.empty:
            fig_trend.add_trace(
                go.Scatter(
                    x=event_days["Tanggal"],
                    y=event_days["Cup"],
                    mode="markers",
                    name="Event Komunitas",
                    marker=dict(color="#C0392B", size=12, symbol="star"),
                )
            )
        fig_trend.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", color="#4A2C18"),
            xaxis=dict(showgrid=False, linecolor="#E5D5C3"),
            yaxis=dict(gridcolor="rgba(229, 213, 195, 0.55)", zeroline=False),
            legend=dict(title="Kategori", orientation="v", x=1.01, y=1),
            margin=dict(l=10, r=10, t=10, b=10),
            height=330,
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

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
                    "Total_Cup": "Jumlah Penjualan (Cup)",
                    "Nama_Produk": "",
                    "Nama_Kategori": "Kategori",
                },
            )
            fig_prod.update_traces(
                textposition="inside",
                insidetextanchor="end",
                textfont=dict(color="#FFFFFF", size=11, family="Plus Jakarta Sans"),
                marker_line_width=0,
            )
            fig_prod.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", color="#4A2C18"),
                xaxis=dict(gridcolor="rgba(229, 213, 195, 0.55)", zeroline=False),
                yaxis=dict(showgrid=False),
                margin=dict(l=5, r=10, t=10, b=10),
                height=340,
            )
            st.plotly_chart(fig_prod, use_container_width=True)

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
                labels={"Nama_Hari": "Hari", "Rata_Cup": "Rata-Rata Cup / Hari"},
            )
            fig_day.update_traces(
                textposition="outside",
                textfont=dict(color="#4A2C18", size=11.5, family="Plus Jakarta Sans"),
                marker_line_width=0,
            )
            fig_day.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Plus Jakarta Sans", color="#4A2C18"),
                xaxis=dict(showgrid=False),
                yaxis=dict(
                    gridcolor="rgba(229, 213, 195, 0.55)",
                    zeroline=False,
                    range=[0, hari_agg["Rata_Cup"].max() * 1.18],
                ),
                coloraxis_colorbar=dict(title="Cup/Hari", thickness=12),
                margin=dict(l=5, r=10, t=10, b=10),
                height=340,
            )
            st.plotly_chart(fig_day, use_container_width=True)

    wkd_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekend"]["Cup"]
    wdy_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekday"]["Cup"]
    if not wkd_series.empty and not wdy_series.empty:
        lift_pct = ((wkd_series.mean() - wdy_series.mean()) / wdy_series.mean()) * 100
        st.markdown(
            f"""
            <div class="coffee-insight-banner">
                ☕ <b>Ringkasan Pola Kunjungan:</b> Rata-rata penjualan akhir pekan mencapai 
                <b>{wkd_series.mean():.1f} cup/hari</b>, berubah sebesar <b>{lift_pct:+.1f}%</b> 
                dibandingkan hari kerja (<b>{wdy_series.mean():.1f} cup/hari</b>).
            </div>
            """,
            unsafe_allow_html=True,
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

    # --- BAGIAN A: SIMULATOR SKENARIO HARIAN ("WHAT-IF") ---
    with st.container(border=True):
        st.markdown(
            '<div class="section-card-title">🎛️ 1. Simulator Skenario Operasional Harian</div>',
            unsafe_allow_html=True,
        )
        st.caption(
            "Sesuaikan tanggal rencana, jadwal acara komunitas, atau skenario promo untuk memperkirakan pesanan dan kebutuhan bahan baku."
        )

        sim_col1, sim_col2, sim_col3, sim_col4 = st.columns(4)
        default_sim_date = (daily_hist["Tanggal"].max() + pd.Timedelta(days=1)).date()

        with sim_col1:
            sim_date = st.date_input("Pilih Tanggal Rencana:", value=default_sim_date)
        with sim_col2:
            sim_event = st.selectbox(
                "Ada Acara / Live Music?",
                ["Tidak Ada Event", "Ada Event Komunitas / Live Music"],
            )
        with sim_col3:
            sim_promo_boost = st.slider(
                "Simulasi Efek Promo / Cuaca (%):",
                min_value=-30,
                max_value=50,
                value=0,
                step=5,
            )
        with sim_col4:
            sim_avg_price = st.number_input(
                "Asumsi Harga Rata-Rata / Cup (Rp):",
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

        st.markdown(
            f"**Hasil Simulasi untuk Hari {hari_map[dow]}, {sim_date.strftime('%d %B %Y')}** "
            f"({'Weekend' if is_wkd else 'Weekday'}{' • Periode Gajian' if is_pay else ''}{' • Event Aktif' if ada_evt else ''}):"
        )

        r1, r2, r3, r4 = st.columns(4)
        with r1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">🥤</div>
                    <div>
                        <div class="kpi-label">Estimasi Pesanan</div>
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
                    <div class="kpi-icon-circle">💰</div>
                    <div>
                        <div class="kpi-label">Proyeksi Omset Bersih</div>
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
                    <div class="kpi-icon-circle">👨‍🍳</div>
                    <div>
                        <div class="kpi-label">Rekomendasi Shift</div>
                        <div class="kpi-value" style="font-size:19px;">{rekomendasi_staf}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-icon-circle">🫘</div>
                    <div>
                        <div class="kpi-label">Kebutuhan Bahan Baku</div>
                        <div class="kpi-value" style="font-size:19px;">{kebutuhan_kopi_kg:.2f} kg Kopi</div>
                        <div class="kpi-sub">{kebutuhan_susu_liter:.1f} L Susu • {adjusted_cup} Cup</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    # --- BAGIAN B: PROYEKSI MULTI-HARI INTERAKTIF (7–30 HARI KE DEPAN) ---
    with st.container(border=True):
        st.markdown(
            '<div class="section-card-title">📅 2. Proyeksi Jadwal Permintaan Multi-Hari</div>',
            unsafe_allow_html=True,
        )

        ctrl_col1, ctrl_col2 = st.columns([1, 2])
        with ctrl_col1:
            horizon_days = st.slider(
                "Rentang Hari Prediksi ke Depan:",
                min_value=7,
                max_value=30,
                value=14,
                step=1,
            )
        with ctrl_col2:
            event_weekdays = st.multiselect(
                "Jadwalkan Event Rutin pada Hari:",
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

        fig_fc = px.bar(
            df_forecast,
            x="Tanggal",
            y="Prediksi_Cup",
            color="Kategori_Hari",
            text="Prediksi_Cup",
            hover_data=[
                "Hari",
                "Jadwal_Event",
                "Proyeksi_Omset_Rp",
                "Rekomendasi_Barista",
            ],
            labels={"Prediksi_Cup": "Estimasi Pesanan (Cup)", "Tanggal": "Tanggal"},
            color_discrete_map={"Weekday": "#7F5539", "Weekend": "#D67D29"},
        )
        fig_fc.update_traces(
            textposition="outside",
            textfont=dict(color="#4A2C18", size=11),
            marker_line_width=0,
        )
        fig_fc.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Plus Jakarta Sans", color="#4A2C18"),
            xaxis=dict(showgrid=False),
            yaxis=dict(
                gridcolor="rgba(229, 213, 195, 0.55)",
                zeroline=False,
                range=[0, df_forecast["Prediksi_Cup"].max() * 1.18],
            ),
            margin=dict(l=10, r=10, t=15, b=10),
            height=330,
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        st.dataframe(df_forecast, use_container_width=True, hide_index=True)

        csv_export = df_forecast.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Unduh Jadwal Proyeksi & Stok (.csv)",
            data=csv_export,
            file_name=f"jadwal_proyeksi_himar_{horizon_days}hari.csv",
            mime="text/csv",
        )
