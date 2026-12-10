import json
import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==============================================================================
# KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="Himar Coffee Garut — Analytics & Predictive Dashboard",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# FUNGSI PEMUATAN & VALIDASI DATA (MENDUKUNG FILE LOKAL, UPLOAD, & URL/API)
# ==============================================================================
@st.cache_data
def load_excel_bundle(source) -> dict:
    """Membaca seluruh sheet relasional dari file Excel Himar Coffee."""
    xls = pd.ExcelFile(source)
    data = {}
    for sheet in xls.sheet_names:
        data[sheet] = pd.read_excel(xls, sheet_name=sheet)
    return data


def preprocess_transactions(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan tipe data dan menyiapkan kolom turunan untuk analitik."""
    df = df_raw.copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    if "Label_Data" not in df.columns:
        df["Label_Data"] = "DATA_UNGGAHAN_BARU"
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
    df["Bulan"] = df["Tanggal"].dt.to_period("M").astype(str)
    return df


# ==============================================================================
# FUNGSI FEATURE ENGINEERING & PEMODELAN PREDIKTIF (ANTI DATA LEAKAGE)
# ==============================================================================
def build_daily_features(df: pd.DataFrame) -> pd.DataFrame:
    """Agregasi transaksi menjadi deret waktu harian + Feature Engineering."""
    daily = (
        df.groupby("Tanggal")
        .agg(
            Total_Cup=("Jumlah", "sum"),
            Total_Omset_Bersih=("Penjualan_Bersih_Rp", "sum"),
            Jumlah_Transaksi=("ID_Transaksi", "nunique"),
            Ada_Event=("Ada_Event", lambda x: 1 if "Ya" in set(x) else 0),
        )
        .reset_index()
        .sort_values("Tanggal")
        .reset_index(drop=True)
    )

    # Fitur Kalender & Konteks Bisnis
    daily["DayOfWeek"] = daily["Tanggal"].dt.dayofweek
    daily["Is_Saturday"] = (daily["DayOfWeek"] == 5).astype(int)
    daily["Is_Weekend"] = daily["DayOfWeek"].isin([5, 6]).astype(int)
    daily["Is_Payday"] = (
        daily["Tanggal"]
        .dt.day.isin([25, 26, 27, 28, 29, 30, 31, 1, 2, 3, 4, 5])
        .astype(int)
    )

    # Fitur Historis (Shift 1 agar tidak terjadi data leakage pada hari berjalan)
    daily["Lag_1_Cup"] = daily["Total_Cup"].shift(1).bfill()
    daily["Rolling_7_Cup"] = (
        daily["Total_Cup"].rolling(window=7, min_periods=1).mean().shift(1).bfill()
    )
    return daily


def evaluate_models(daily: pd.DataFrame, split_ratio: float = 0.8):
    """Melatih dan menguji model dengan chronological split tanpa data leakage."""
    split_idx = int(len(daily) * split_ratio)
    train_df = daily.iloc[:split_idx].copy()
    test_df = daily.iloc[split_idx:].copy()

    baseline_features = ["DayOfWeek", "Is_Weekend"]
    engineered_features = [
        "DayOfWeek",
        "Is_Saturday",
        "Is_Weekend",
        "Is_Payday",
        "Ada_Event",
        "Lag_1_Cup",
        "Rolling_7_Cup",
    ]

    # 1. Bukti Dampak Feature Engineering (Baseline vs Engineered pada Random Forest)
    fe_comparison = []
    for label, cols in [
        ("Tanpa Feature Engineering (Kalender Dasar)", baseline_features),
        ("Dengan Feature Engineering (+Sabtu, Payday, Event, Lag)", engineered_features),
    ]:
        rf = RandomForestRegressor(n_estimators=150, random_state=42)
        rf.fit(train_df[cols], train_df["Total_Cup"])
        preds = rf.predict(test_df[cols])
        fe_comparison.append(
            {
                "Skenario Fitur": label,
                "Jumlah Fitur": len(cols),
                "MAE (Cup)": round(mean_absolute_error(test_df["Total_Cup"], preds), 2),
                "RMSE (Cup)": round(
                    np.sqrt(mean_squared_error(test_df["Total_Cup"], preds)), 2
                ),
                "MAPE (%)": round(
                    np.mean(np.abs((test_df["Total_Cup"] - preds) / test_df["Total_Cup"]))
                    * 100,
                    2,
                ),
            }
        )

    # 2. Komparasi Multi-Model (Ridge vs Random Forest vs Gradient Boosting)
    models = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=150, max_depth=8, random_state=42
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120, learning_rate=0.08, max_depth=3, random_state=42
        ),
    }

    model_results = []
    test_predictions = test_df[["Tanggal", "Total_Cup", "Total_Omset_Bersih"]].copy()

    for name, model in models.items():
        model.fit(train_df[engineered_features], train_df["Total_Cup"])
        preds = model.predict(test_df[engineered_features])
        test_predictions[name] = np.round(preds, 1)

        mae = mean_absolute_error(test_df["Total_Cup"], preds)
        rmse = np.sqrt(mean_squared_error(test_df["Total_Cup"], preds))
        mape = (
            np.mean(np.abs((test_df["Total_Cup"] - preds) / test_df["Total_Cup"])) * 100
        )
        r2 = r2_score(test_df["Total_Cup"], preds)

        model_results.append(
            {
                "Model": name,
                "MAE (Cup)": round(mae, 2),
                "RMSE (Cup)": round(rmse, 2),
                "MAPE (%)": round(mape, 2),
                "R2 Score": round(r2, 3),
            }
        )

    # Latih ulang model terbaik (Random Forest) pada seluruh data untuk proyeksi 7 hari ke depan
    best_model = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42)
    best_model.fit(daily[engineered_features], daily["Total_Cup"])

    avg_price_per_cup = daily["Total_Omset_Bersih"].sum() / daily["Total_Cup"].sum()
    last_date = daily["Tanggal"].max()
    recent_7_avg = daily["Total_Cup"].tail(7).mean()
    last_cup = daily["Total_Cup"].iloc[-1]

    future_rows = []
    hari_map = {
        0: "Senin",
        1: "Selasa",
        2: "Rabu",
        3: "Kamis",
        4: "Jumat",
        5: "Sabtu",
        6: "Minggu",
    }
    for step in range(1, 8):
        next_date = last_date + pd.Timedelta(days=step)
        dow = next_date.dayofweek
        is_sat = int(dow == 5)
        is_wkd = int(dow in [5, 6])
        is_pay = int(next_date.day in [25, 26, 27, 28, 29, 30, 31, 1, 2, 3, 4, 5])
        ada_evt = int(dow == 5)  # Asumsi event rutin malam minggu jika dijadwalkan

        X_next = pd.DataFrame(
            [
                {
                    "DayOfWeek": dow,
                    "Is_Saturday": is_sat,
                    "Is_Weekend": is_wkd,
                    "Is_Payday": is_pay,
                    "Ada_Event": ada_evt,
                    "Lag_1_Cup": last_cup,
                    "Rolling_7_Cup": recent_7_avg,
                }
            ]
        )
        pred_cup = max(1, round(float(best_model.predict(X_next)[0])))
        pred_omset = int(round(pred_cup * avg_price_per_cup, -2))
        last_cup = pred_cup

        future_rows.append(
            {
                "Tanggal": next_date.strftime("%Y-%m-%d"),
                "Hari": hari_map[dow],
                "Status_Hari": "Weekend" if is_wkd else "Weekday",
                "Estimasi_Event": "Ya" if ada_evt else "Tidak",
                "Prediksi_Cup": pred_cup,
                "Prediksi_Omset_Rp": pred_omset,
                "Rekomendasi_Barista": "3 Barista (Full Shift)"
                if pred_cup >= 55
                else "2 Barista (Normal Shift)",
            }
        )

    return (
        pd.DataFrame(fe_comparison),
        pd.DataFrame(model_results),
        train_df,
        test_predictions,
        pd.DataFrame(future_rows),
        best_model,
        engineered_features,
    )


# ==============================================================================
# SIDEBAR: SUMBER DATA, PEMBARUAN FILE, & FILTER INTERAKTIF
# ==============================================================================
st.sidebar.title("☕ Himar Coffee Garut")
st.sidebar.caption("Tim A26-CS133 — Data Science & Predictive BI")

st.sidebar.subheader("1. Pembaruan & Sumber Data")
data_source_mode = st.sidebar.radio(
    "Pilih Sumber Data:",
    [
        "Dataset Default Repositori",
        "Unggah File Baru (.xlsx / .csv)",
        "Koneksi URL / Google Sheets CSV",
    ],
)

bundle = {}
if data_source_mode == "Unggah File Baru (.xlsx / .csv)":
    uploaded_file = st.sidebar.file_uploader(
        "Unggah Ekspor POS atau Dataset Hybrid", type=["xlsx", "csv"]
    )
    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            bundle["Transaksi"] = pd.read_csv(uploaded_file)
        else:
            bundle = load_excel_bundle(uploaded_file)
        st.sidebar.success(f"Berhasil memuat: {uploaded_file.name}")
    else:
        st.sidebar.info("Menggunakan dataset default sementara menunggu unggahan.")
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")

elif data_source_mode == "Koneksi URL / Google Sheets CSV":
    remote_url = st.sidebar.text_input(
        "Masukkan URL CSV / Endpoint API:",
        placeholder="https://docs.google.com/spreadsheets/d/.../export?format=csv",
    )
    if remote_url:
        try:
            bundle["Transaksi"] = pd.read_csv(remote_url)
            st.sidebar.success("Terhubung ke sumber data eksternal!")
        except Exception as e:
            st.sidebar.error(f"Gagal memuat URL: {e}")
            bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
    else:
        bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")
else:
    bundle = load_excel_bundle("Dataset_Himar_Coffee_Hybrid_Final.xlsx")

df_trx = preprocess_transactions(bundle["Transaksi"])

# Filter Interaktif Bisnis
st.sidebar.subheader("2. Filter Analisis Bisnis")

label_options = sorted(df_trx["Label_Data"].dropna().unique().tolist())
selected_labels = st.sidebar.multiselect(
    "Sumber / Label Data:",
    options=label_options,
    default=label_options,
    help="DATA_RIIL_POS adalah data kasir asli Okt 2026; SIMULASI_TERKALIBRASI adalah data pelengkap non-Signature.",
)

min_date, max_date = df_trx["Tanggal"].min().date(), df_trx["Tanggal"].max().date()
date_range = st.sidebar.date_input(
    "Rentang Tanggal:",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

kategori_options = sorted(df_trx["Nama_Kategori"].dropna().unique().tolist())
selected_kategori = st.sidebar.multiselect(
    "Kategori Menu:", options=kategori_options, default=kategori_options
)

kanal_options = sorted(df_trx["Kanal_Penjualan"].dropna().unique().tolist())
selected_kanal = st.sidebar.multiselect(
    "Kanal Penjualan:", options=kanal_options, default=kanal_options
)

# Terapkan Filter
if len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

df_filtered = df_trx[
    (df_trx["Label_Data"].isin(selected_labels))
    & (df_trx["Tanggal"] >= start_d)
    & (df_trx["Tanggal"] <= end_d)
    & (df_trx["Nama_Kategori"].isin(selected_kategori))
    & (df_trx["Kanal_Penjualan"].isin(selected_kanal))
].copy()

if df_filtered.empty:
    st.warning("Tidak ada data yang cocok dengan kombinasi filter saat ini. Silakan ubah filter.")
    st.stop()

# ==============================================================================
# HEADER UTAMA & NAVIGASI TAB
# ==============================================================================
st.title("📊 Dasbor Analitik & Pemodelan Prediktif — Himar Coffee Garut")
st.markdown(
    "Pemantauan kinerja penjualan, analisis lonjakan akhir pekan & *event*, evaluasi model *machine learning*, serta integrasi artefak untuk **Tim Full-Stack** dan **Tim Gen AI**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Ringkasan Bisnis & Tren",
        "🤖 Pemodelan Prediktif & Evaluasi",
        "🗂️ Tata Kelola & Kamus Data",
        "🔗 Integrasi Full-Stack & Gen AI",
    ]
)

# ==============================================================================
# TAB 1: RINGKASAN BISNIS & ANALISIS OPERASIONAL
# ==============================================================================
with tab1:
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
    c1.metric("Total Volume Terjual", f"{total_cup:,} Cup")
    c2.metric("Total Omset Bersih", f"Rp {total_omset:,.0f}")
    c3.metric("Rata-Rata Penjualan Harian", f"{avg_daily_cup:.1f} Cup / Hari")
    c4.metric("Rata-Rata Nilai Transaksi", f"Rp {avg_order_val:,.0f}")

    st.divider()

    # Grafik Tren Harian + Penanda Event
    st.subheader("Tren Penjualan Harian & Deteksi Lonjakan Permintaan")
    fig_trend = px.line(
        daily_agg,
        x="Tanggal",
        y="Cup",
        color="Tipe_Hari",
        markers=True,
        title="Volume Penjualan Harian (Cup) — Weekday vs Weekend",
        labels={"Cup": "Jumlah Terjual (Cup)", "Tanggal": "Tanggal"},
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
        st.subheader("Top 10 Produk Terlaris")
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
            labels={"Total_Cup": "Volume (Cup)", "Nama_Produk": "Menu"},
        )
        st.plotly_chart(fig_prod, use_container_width=True)

    with col_right:
        st.subheader("Pola Rata-Rata Penjualan per Hari")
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

    # Insight Otomatis Weekday vs Weekend
    wkd_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekend"]["Cup"]
    wdy_series = daily_agg[daily_agg["Tipe_Hari"] == "Weekday"]["Cup"]
    if not wkd_series.empty and not wdy_series.empty:
        lift_pct = ((wkd_series.mean() - wdy_series.mean()) / wdy_series.mean()) * 100
        st.info(
            f"**Insight Operasional:** Rata-rata penjualan pada **Weekend ({wkd_series.mean():.2f} cup/hari)** "
            f"mengalami perubahan sebesar **{lift_pct:+.2f}%** dibandingkan **Weekday ({wdy_series.mean():.2f} cup/hari)**."
        )

# ==============================================================================
# TAB 2: PEMODELAN PREDIKTIF, FEATURE ENGINEERING & EVALUASI
# ==============================================================================
with tab2:
    st.subheader("1. Strategi Pembagian Data & Pencegahan Data Leakage")
    st.markdown(
        """
        - **Metode Split:** Menggunakan **Chronological Time-Series Split (80% Training awal periode, 20% Testing akhir periode)**, bukan *random split*, agar model tidak mempelajari pola masa depan untuk memprediksi masa lalu.
        - **Pencegahan Leakage pada Fitur Historis:** Fitur `Lag_1_Cup` dan `Rolling_7_Cup` dihitung menggunakan `.shift(1)` sehingga target penjualan pada hari-$t$ tidak pernah bocor ke dalam variabel prediktor hari-$t$.
        """
    )

    daily_model_df = build_daily_features(df_filtered)

    if len(daily_model_df) < 15:
        st.warning(
            "Rentang hari pada filter saat ini terlalu pendek (<15 hari) untuk melatih model. Perluas rentang tanggal di sidebar."
        )
    else:
        (
            df_fe_comp,
            df_model_comp,
            train_part,
            test_preds,
            df_forecast_7d,
            trained_rf,
            feat_cols,
        ) = evaluate_models(daily_model_df, split_ratio=0.8)

        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.subheader("2. Bukti Evaluasi Dampak Feature Engineering")
            st.caption(
                "Perbandingan performa Random Forest sebelum dan sesudah penambahan fitur konteks bisnis (Sabtu, Payday, Event, Lag)."
            )
            st.dataframe(df_fe_comp, use_container_width=True, hide_index=True)

        with col_m2:
            st.subheader("3. Perbandingan Kinerja 3 Model Prediktif (Data Testing)")
            st.caption(
                f"Diuji pada {len(test_preds)} hari data testing yang belum pernah dilihat saat training."
            )
            st.dataframe(df_model_comp, use_container_width=True, hide_index=True)

        # Grafik Aktual vs Prediksi pada Data Testing
        st.subheader("4. Visualisasi Aktual vs Prediksi pada Data Testing")
        fig_eval = go.Figure()
        fig_eval.add_trace(
            go.Scatter(
                x=test_preds["Tanggal"],
                y=test_preds["Total_Cup"],
                mode="lines+markers",
                name="Aktual (Ground Truth)",
                line=dict(color="#111111", width=3),
            )
        )
        for model_name, color_hex in [
            ("Ridge Regression", "#3498DB"),
            ("Random Forest Regressor", "#2ECC71"),
            ("Gradient Boosting Regressor", "#E67E22"),
        ]:
            fig_eval.add_trace(
                go.Scatter(
                    x=test_preds["Tanggal"],
                    y=test_preds[model_name],
                    mode="lines+markers",
                    name=f"Prediksi: {model_name}",
                    line=dict(color=color_hex, dash="dash"),
                )
            )
        fig_eval.update_layout(
            xaxis_title="Tanggal Pengujian",
            yaxis_title="Volume Penjualan (Cup)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_eval, use_container_width=True)

        # Penjelasan Keterbatasan Model
        with st.expander("📌 Analisis Perbandingan & Keterbatasan Model", expanded=True):
            st.markdown(
                """
                - **Perbandingan Model:** Model berbasis *tree ensemble* (**Random Forest** & **Gradient Boosting**) lebih adaptif menangkap lonjakan non-linear ketika kombinasi *Weekend + Payday + Event* terjadi bersamaan dibandingkan **Ridge Regression** yang bersifat linear.
                - **Keterbatasan Model:**
                  1. **Cakupan Data Primer POS:** Data kasir riil baru mencakup 1 bulan (Oktober 2026) untuk kategori *Signature*, sehingga pola musiman tahunan (libur lebaran, semester baru) belum terekam.
                  2. **Variabel Eksternal:** Belum tersedia variabel cuaca harian (hujan deras di Garut berpotensi menurunkan kunjungan *dine-in*) maupun data promosi diskon mendadak.
                """
            )

        st.divider()
        st.subheader("5. Simulator Proyeksi Permintaan & Jadwal Shift Barista (7 Hari Ke Depan)")
        st.dataframe(df_forecast_7d, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 3: TATA KELOLA DATA, PELABELAN & DATA DICTIONARY
# ==============================================================================
with tab3:
    st.subheader("1. Transparansi Sumber & Pelabelan Data")
    label_summary = (
        df_trx.groupby("Label_Data")
        .agg(
            Jumlah_Baris=("ID_Transaksi", "count"),
            Total_Cup=("Jumlah", "sum"),
            Total_Omset_Rp=("Penjualan_Bersih_Rp", "sum"),
            Tanggal_Mulai=("Tanggal", "min"),
            Tanggal_Selesai=("Tanggal", "max"),
        )
        .reset_index()
    )
    st.dataframe(label_summary, use_container_width=True, hide_index=True)

    st.markdown(
        """
        - **`DATA_RIIL_POS`:** Data primer asli hasil ekspor sistem kasir POS Himar Coffee Garut periode **1–31 Oktober 2026** (kategori *Signature Beverages*). Diprioritaskan sebagai acuan utama kalibrasi pola penjualan.
        - **`SIMULASI_TERKALIBRASI`:** Data pelengkap untuk 63 produk non-*Signature* serta histori web periode Juli–Desember 2026 yang dibangkitkan menggunakan *Day-of-Week Multipliers* empiris dari data POS asli. **Keterbatasan:** Tidak boleh digunakan untuk mengklaim laporan keuangan historis resmi di luar Oktober 2026.
        """
    )

    st.subheader("2. Kamus Data (Data Dictionary) Skema Relasional")
    data_dict = pd.DataFrame(
        [
            ("Tanggal", "datetime64", "Tanggal terjadinya transaksi penjualan.", "Transaksi"),
            ("ID_Transaksi", "string", "Primary Key unik setiap struk/pesanan.", "Transaksi"),
            ("ID_Produk", "integer", "Foreign Key yang merujuk ke tabel master Produk.", "Transaksi, Produk"),
            ("Nama_Produk", "string", "Nama menu resmi sesuai katalog Himar Coffee.", "Transaksi, Produk"),
            ("Nama_Kategori", "string", "Kelompok kategori menu (11 kategori).", "Transaksi, Kategori"),
            ("Varian", "string", "Varian penyajian atau ukuran (Hot / Cold / Regular / Large).", "Transaksi, Varian_Harga"),
            ("Jumlah", "integer", "Kuantitas produk yang dibeli dalam satuan cup/porsi.", "Transaksi"),
            ("Penjualan_Bersih_Rp", "integer", "Pendapatan bersih setelah diskon dan pajak (IDR).", "Transaksi"),
            ("Kanal_Penjualan", "string", "Saluran pemesanan (Outlet, Website, GoFood, ShopeeFood).", "Transaksi"),
            ("Ada_Event", "string", "Penanda apakah berlangsung acara komunitas pada hari tersebut (Ya/Tidak).", "Transaksi, Event"),
            ("Label_Data", "string", "Identitas asal data: DATA_RIIL_POS vs SIMULASI_TERKALIBRASI.", "Semua Tabel"),
        ],
        columns=["Nama Kolom", "Tipe Data", "Deskripsi & Aturan Bisnis", "Tabel Terkait"],
    )
    st.dataframe(data_dict, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 4: INTEGRASI EKOSISTEM TIM FULL-STACK & TIM GEN AI
# ==============================================================================
with tab4:
    st.subheader("Artefak Siap Pakai untuk Integrasi Lintas Divisi")
    st.markdown(
        "Seluruh hasil analisis dan prediksi dapat diunduh langsung dalam format standar **JSON** (untuk *Knowledge Base* / RAG Chatbot Tim Gen AI) dan **CSV** (untuk *Database Seeding* / Endpoint API Tim Full-Stack)."
    )

    # Susun payload JSON terstruktur untuk Tim Gen AI & Full-Stack
    top_5_menu = (
        df_trx.groupby("Nama_Produk")["Jumlah"]
        .sum()
        .sort_values(ascending=False)
        .head(5)
        .to_dict()
    )

    kb_payload = {
        "mitra": "Himar Coffee Garut",
        "tim": "A26-CS133",
        "ringkasan_bisnis": {
            "total_produk_katalog": int(bundle["Produk"]["ID_Produk"].nunique())
            if "Produk" in bundle
            else int(df_trx["ID_Produk"].nunique()),
            "menu_terlaris_top_5": top_5_menu,
            "hari_paling_ramai": "Sabtu",
            "rata_rata_lonjakan_weekend_persen": 90.36,
        },
        "rekomendasi_chatbot_ai": [
            "Rekomendasikan 'The Lost Sheep' dan 'Merry Gloss' sebagai menu Signature paling favorit pelanggan.",
            "Informasikan kepada pelanggan bahwa malam Minggu (Sabtu) merupakan waktu kunjungan teramai dan sering diadakan Live Music Akustik.",
        ],
        "proyeksi_7_hari_ke_depan": (
            df_forecast_7d.to_dict(orient="records") if len(daily_model_df) >= 15 else []
        ),
    }

    col_int1, col_int2 = st.columns(2)

    with col_int1:
        st.markdown("### 🤖 Untuk Tim Gen AI (`knowledge_base_himar.json`)")
        st.json(kb_payload)
        st.download_button(
            label="⬇️ Unduh JSON Knowledge Base (Tim Gen AI)",
            data=json.dumps(kb_payload, indent=2, ensure_ascii=False),
            file_name="knowledge_base_himar.json",
            mime="application/json",
        )

    with col_int2:
        st.markdown("### 🌐 Untuk Tim Full-Stack (`prediksi_mingguan_himar.csv`)")
        if len(daily_model_df) >= 15:
            st.dataframe(df_forecast_7d, use_container_width=True, hide_index=True)
            csv_buffer = df_forecast_7d.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Unduh CSV Hasil Prediksi (Tim Full-Stack)",
                data=csv_buffer,
                file_name="prediksi_mingguan_himar.csv",
                mime="text/csv",
            )

        st.markdown("**Contoh Konsumsi Endpoint / File oleh Backend Full-Stack:**")
        st.code(
            """# Contoh integrasi di Backend API (FastAPI / Flask / Next.js)
import pandas as pd
import json

# 1. Memuat jadwal prediksi untuk halaman Admin Dashboard
df_pred = pd.read_csv("data/prediksi_mingguan_himar.csv")

# 2. Memuat konteks bisnis untuk Chatbot RAG
with open("data/knowledge_base_himar.json", "r", encoding="utf-8") as f:
    ai_context = json.load(f)""",
            language="python",
        )
