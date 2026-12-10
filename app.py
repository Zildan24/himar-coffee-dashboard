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
    page_title="Himar Coffee Garut — Business & Forecasting Dashboard",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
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
st.sidebar.title("☕ Himar Coffee Garut")
st.sidebar.caption("Dasbor Pemantauan Bisnis & Perencanaan Operasional")

st.sidebar.subheader("1. Sumber Data Penjualan")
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

st.sidebar.subheader("2. Filter Tampilan")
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
# HEADER & NAVIGASI DUA TAB UTAMA
# ==============================================================================
st.title("☕ Himar Coffee Garut — Dasbor Analitik & Prediksi Penjualan")
st.caption(
    "Pantau performa penjualan harian, identifikasi jam dan hari ramai, serta simulasikan kebutuhan stok & barista."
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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Penjualan", f"{total_cup:,} Cup")
    c2.metric("Pendapatan Bersih", f"Rp {total_omset:,.0f}")
    c3.metric("Rata-Rata Harian", f"{avg_daily_cup:.1f} Cup / Hari")
    c4.metric("Rata-Rata Per Struk", f"Rp {avg_order_val:,.0f}")

    st.divider()

    st.subheader("Tren Penjualan Harian & Momen Event Komunitas")
    fig_trend = px.line(
        daily_agg,
        x="Tanggal",
        y="Cup",
        color="Tipe_Hari",
        markers=True,
        labels={"Cup": "Volume Terjual (Cup)", "Tanggal": "Tanggal", "Tipe_Hari": "Kategori Hari"},
        color_discrete_map={"Weekday": "#4B6CB7", "Weekend": "#E67E22"},
    )
    event_days = daily_agg[daily_agg["Ada_Event"] == "Ya"]
    if not event_days.empty:
        fig_trend.add_trace(
            go.Scatter(
                x=event_days["Tanggal"],
                y=event_days["Cup"],
                mode="markers",
                name="Hari Event Komunitas",
                marker=dict(color="#E74C3C", size=12, symbol="star"),
            )
        )
    st.plotly_chart(fig_trend, use_container_width=True)

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Top 10 Menu Terlaris")
        top_prod = (
            df_filtered.groupby(["Nama_Produk", "Nama_Kategori"])
            .agg(Total_Cup=("Jumlah", "sum"), Omset_Rp=("Penjualan_Bersih_Rp", "sum"))
            .reset_index()
            .sort_values("Total_Cup", ascending=False)
            .head(10)
        )
        fig_prod = px.bar(
            top_prod.sort_values("Total_Cup", ascending=True),
            x="Total_Cup",
            y="Nama_Produk",
            color="Nama_Kategori",
            orientation="h",
            text="Total_Cup",
            labels={"Total_Cup": "Terjual (Cup)", "Nama_Produk": "Menu", "Nama_Kategori": "Kategori"},
        )
        st.plotly_chart(fig_prod, use_container_width=True)

    with col_right:
        st.subheader("Rata-Rata Penjualan per Hari")
        urutan_hari = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
        hari_agg = (
            daily_agg.groupby("Nama_Hari")
            .agg(Rata_Cup=("Cup", "mean"), Rata_Omset=("Omset", "mean"))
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
            color_continuous_scale="YlOrBr",
            labels={"Nama_Hari": "Hari", "Rata_Cup": "Rata-Rata Cup / Hari"},
        )
        st.plotly_chart(fig_day, use_container_width=True)

    wkd_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekend"]["Cup"]
    wdy_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekday"]["Cup"]
    if not wkd_series.empty and not wdy_series.empty:
        lift_pct = ((wkd_series.mean() - wdy_series.mean()) / wdy_series.mean()) * 100
        st.info(
            f"**Ringkasan Pola Kunjungan:** Penjualan akhir pekan (**{wkd_series.mean():.1f} cup/hari**) "
            f"berbeda **{lift_pct:+.1f}%** dibandingkan hari kerja (**{wdy_series.mean():.1f} cup/hari**)."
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
    st.subheader("1. Simulator Skenario Operasional Harian")
    st.caption(
        "Ubah tanggal, rencana acara komunitas, atau target promo di bawah ini untuk melihat estimasi pesanan dan kebutuhan bahan baku."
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
            help="Geser positif jika ada promo diskon/cuaca cerah, atau negatif jika hujan deras.",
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

    # Kalkulasi kebutuhan bahan baku & staf barista
    kebutuhan_kopi_kg = (adjusted_cup * 18) / 1000  # Asumsi 18 gram espresso/cup
    kebutuhan_susu_liter = (adjusted_cup * 150) / 1000  # Asumsi rata-rata 150 ml susu/cup
    rekomendasi_staf = (
        "3 Barista (Full Shift)"
        if adjusted_cup >= 60
        else ("2 Barista + 1 Runner" if adjusted_cup >= 40 else "2 Barista (Normal Shift)")
    )

    st.markdown(
        f"**Hasil Simulasi untuk Hari {hari_map[dow]}, {sim_date.strftime('%d %B %Y')}** "
        f"({'Weekend' if is_wkd else 'Weekday'}{' • Periode Gajian' if is_pay else ''}{' • Event Aktif' if ada_evt else ''}):"
    )

    res1, res2, res3, res4 = st.columns(4)
    res1.metric("Estimasi Pesanan", f"{adjusted_cup} Cup")
    res2.metric("Proyeksi Omset Bersih", f"Rp {est_omset:,.0f}")
    res3.metric("Rekomendasi Shift Staf", rekomendasi_staf)
    res4.metric(
        "Estimasi Bahan Baku Utama",
        f"{kebutuhan_kopi_kg:.2f} kg Kopi",
        delta=f"{kebutuhan_susu_liter:.1f} L Susu & {adjusted_cup} Cup",
        delta_color="off",
    )

    st.divider()

    # --- BAGIAN B: PROYEKSI MULTI-HARI INTERAKTIF (7–30 HARI KE DEPAN) ---
    st.subheader("2. Proyeksi Jadwal Permintaan Multi-Hari")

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
            options=["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"],
            default=["Sabtu"],
            help="Pilih hari dalam seminggu yang direncanakan mengadakan live music atau acara komunitas.",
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
        hover_data=["Hari", "Jadwal_Event", "Proyeksi_Omset_Rp", "Rekomendasi_Barista"],
        title=f"Proyeksi Permintaan Harian ({horizon_days} Hari Ke Depan)",
        labels={"Prediksi_Cup": "Estimasi Pesanan (Cup)", "Tanggal": "Tanggal"},
        color_discrete_map={"Weekday": "#4B6CB7", "Weekend": "#E67E22"},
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
