import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------------
# 1. KONFIGURASI HALAMAN & CUSTOM CSS (WARM COFFEE THEME)
# ---------------------------------------------------------
st.set_page_config(
    page_title="Himar Coffee - ML Demand & Menu Predictor",
    page_icon="☕",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp {
        background-color: #F8F3ED;
    }
    .header-card {
        background-color: #FFFDF9;
        padding: 22px 30px;
        border-radius: 20px;
        box-shadow: 0px 4px 18px rgba(92, 58, 33, 0.06);
        margin-bottom: 22px;
        border: 1px solid #EFE4D8;
        display: flex;
        align-items: center;
        gap: 16px;
    }
    .icon-box-header {
        width: 52px;
        height: 52px;
        border-radius: 50%;
        background-color: #F4EBE1;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 26px;
        flex-shrink: 0;
    }
    .metric-card-custom {
        background-color: #FFFDF9;
        padding: 18px 20px;
        border-radius: 18px;
        box-shadow: 0px 4px 16px rgba(92, 58, 33, 0.05);
        border: 1px solid #EFE4D8;
        display: flex;
        align-items: center;
        gap: 16px;
        min-height: 100px;
    }
    .metric-icon-square {
        width: 48px;
        height: 48px;
        border-radius: 14px;
        background-color: #F4EBE1;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 22px;
        color: #5C3A21;
        flex-shrink: 0;
    }
    .metric-title-custom {
        font-size: 13px;
        font-weight: 600;
        color: #7A6555;
        margin-bottom: 2px;
    }
    .metric-value-custom {
        font-size: 22px;
        font-weight: 800;
        color: #3D2314;
        line-height: 1.2;
    }
    .chart-card {
        background-color: #FFFDF9;
        padding: 22px;
        border-radius: 20px;
        box-shadow: 0px 4px 18px rgba(92, 58, 33, 0.05);
        border: 1px solid #EFE4D8;
        margin-top: 10px;
    }
    .chart-title {
        font-size: 17px;
        font-weight: 800;
        color: #3D2314;
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 15px;
    }
    .chart-title-icon {
        width: 32px;
        height: 32px;
        border-radius: 8px;
        background-color: #3D2314;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# 2. LOAD DATA DARI EXCEL
# ---------------------------------------------------------
EXCEL_FILE = "Data Sementara Himar Coffee.xlsx"

@st.cache_data(ttl=300)
def load_data(file_path):
    if not os.path.exists(file_path):
        return None
    xls = pd.ExcelFile(file_path)
    df = pd.read_excel(xls, sheet_name='Transaksi')
    return df

df_trx = load_data(EXCEL_FILE)

if df_trx is None or df_trx.empty:
    st.error(f"❌ File `{EXCEL_FILE}` tidak ditemukan di folder `db himar`!")
    st.stop()

df_trx['Tanggal'] = pd.to_datetime(df_trx['Tanggal'])

# ---------------------------------------------------------
# 3. SIDEBAR NAVIGASI
# ---------------------------------------------------------
st.sidebar.title("Himar Coffee Garut ☕")
menu = st.sidebar.radio(
    "Pilih Tampilan:",
    ["📊 Overview Penjualan", "🤖 ML Sales & Menu Predictor", "📋 Data Transaksi Logs"]
)

# ---------------------------------------------------------
# TAB 1: OVERVIEW PENJUALAN
# ---------------------------------------------------------
if menu == "📊 Overview Penjualan":
    st.markdown("""
        <div class="header-card">
            <div class="icon-box-header">☕</div>
            <div>
                <h2 style="margin:0; color:#3D2314; font-weight:800; font-size:24px;">Overview Penjualan Himar Coffee</h2>
                <p style="margin:3px 0 0 0; color:#7A6555; font-size:13px;">Ringkasan performa transaksi historis kedai kopi Garut.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    df_success = df_trx[df_trx['Status_Transaksi'] == 'Selesai']
    
    total_omset = df_success['Penjualan_Bersih_Rp'].sum()
    total_trx = df_success['ID_Transaksi'].nunique()
    total_terjual = df_success['Jumlah'].sum()
    total_batal = len(df_trx[df_trx['Status_Transaksi'] == 'Dibatalkan'])

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
            <div class="metric-card-custom">
                <div class="metric-icon-square">📄</div>
                <div>
                    <div class="metric-title-custom">Total Omset Bersih</div>
                    <div class="metric-value-custom">Rp {total_omset:,.0f}</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown(f"""
            <div class="metric-card-custom">
                <div class="metric-icon-square">🛒</div>
                <div>
                    <div class="metric-title-custom">Total Transaksi Selesai</div>
                    <div class="metric-value-custom">{total_trx:,} Trx</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with m3:
        st.markdown(f"""
            <div class="metric-card-custom">
                <div class="metric-icon-square">☕</div>
                <div>
                    <div class="metric-title-custom">Total Terjual</div>
                    <div class="metric-value-custom">{total_terjual:,} Cup/Porsi</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    with m4:
        st.markdown(f"""
            <div class="metric-card-custom">
                <div class="metric-icon-square">📊</div>
                <div>
                    <div class="metric-title-custom">Transaksi Dibatalkan</div>
                    <div class="metric-value-custom">{total_batal} Trx</div>
                </div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_chart1, col_chart2 = st.columns([1.1, 0.9])
    with col_chart1:
        st.markdown("""
            <div class="chart-card">
                <div class="chart-title">
                    <div class="chart-title-icon">📈</div>
                    <span>Tren Omset Harian</span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        daily_trend = df_success.groupby('Tanggal')['Penjualan_Bersih_Rp'].sum().reset_index()
        fig_line = px.line(daily_trend, x='Tanggal', y='Penjualan_Bersih_Rp')
        fig_line.update_traces(line_color='#3D2314', line_width=1.8)
        fig_line.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False, title=""), yaxis=dict(showgrid=True, gridcolor='#EFE4D8', title=""),
            height=320
        )
        st.plotly_chart(fig_line, use_container_width=True)

    with col_chart2:
        st.markdown("""
            <div class="chart-card">
                <div class="chart-title">
                    <div class="chart-title-icon">☕</div>
                    <span>Penjualan Per Kanal</span>
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        channel_summary = df_success.groupby('Kanal_Penjualan')['Penjualan_Bersih_Rp'].sum().reset_index()
        channel_summary = channel_summary.sort_values(by='Penjualan_Bersih_Rp', ascending=False)
        fig_bar = px.bar(channel_summary, x='Kanal_Penjualan', y='Penjualan_Bersih_Rp')
        fig_bar.update_traces(marker_color='#5C3A21', marker_line_width=0)
        fig_bar.update_layout(
            plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis=dict(showgrid=False, title=""), yaxis=dict(showgrid=True, gridcolor='#EFE4D8', title=""),
            height=320
        )
        st.plotly_chart(fig_bar, use_container_width=True)

# ---------------------------------------------------------
# TAB 2: ML SALES & PER-MENU PREDICTOR
# ---------------------------------------------------------
elif menu == "🤖 ML Sales & Menu Predictor":
    st.markdown("""
        <div class="header-card">
            <div class="icon-box-header">🤖</div>
            <div>
                <h2 style="margin:0; color:#3D2314; font-weight:800; font-size:24px;">AI Demand & Per-Menu Predictor</h2>
                <p style="margin:3px 0 0 0; color:#7A6555; font-size:13px;">Model Machine Learning memprediksi estimasi omset harian serta rincian kuantitas per nama menu.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # 1. PERSIAPAN DATASET PER MENU UNTUK MULTI-OUTPUT MODEL
    @st.cache_resource(ttl=600)
    def train_menu_forecasting_models(df):
        df_valid = df[df['Status_Transaksi'] == 'Selesai'].copy()
        
        # Buat Kolom Fitur Tanggal Terlebih Dahulu
        df_valid['Hari'] = df_valid['Tanggal'].dt.dayofweek
        df_valid['Bulan'] = df_valid['Tanggal'].dt.month
        df_valid['Is_Weekend'] = df_valid['Hari'].apply(lambda x: 1 if x >= 5 else 0)
        df_valid['Ada_Event_Num'] = df_valid['Ada_Event'].apply(lambda x: 1 if x == 'Ya' else 0)

        # Agregasi Omset & Total Porsi Harian Overall
        daily_overall = df_valid.groupby('Tanggal').agg({
            'Penjualan_Bersih_Rp': 'sum',
            'Jumlah': 'sum',
            'Hari': 'first',
            'Bulan': 'first',
            'Is_Weekend': 'first',
            'Ada_Event_Num': 'first'
        }).reset_index()

        # Model 1: Total Omset Harian
        X_overall = daily_overall[['Hari', 'Bulan', 'Is_Weekend', 'Ada_Event_Num']]
        y_omset = daily_overall['Penjualan_Bersih_Rp']

        model_omset = RandomForestRegressor(n_estimators=100, random_state=42)
        model_omset.fit(X_overall, y_omset)

        # Model 2: Matrix Multi-Output Per Nama Menu
        pivot_menu = df_valid.pivot_table(
            index=['Tanggal', 'Hari', 'Bulan', 'Is_Weekend', 'Ada_Event_Num'],
            columns='Nama_Produk',
            values='Jumlah',
            aggfunc='sum',
            fill_value=0
        ).reset_index()

        X_menu = pivot_menu[['Hari', 'Bulan', 'Is_Weekend', 'Ada_Event_Num']]
        y_menu = pivot_menu.drop(columns=['Tanggal', 'Hari', 'Bulan', 'Is_Weekend', 'Ada_Event_Num'])

        model_menu = RandomForestRegressor(n_estimators=100, random_state=42)
        model_menu.fit(X_menu, y_menu)

        return model_omset, model_menu, y_menu.columns
    
        # Rename Ada_Event_Num dari lambda
        pivot_menu.rename(columns={'Ada_Event_Num': 'Ada_Event'}, inplace=False)

        X_menu = pivot_menu[['Hari', 'Bulan', 'Is_Weekend']]
        # Tambahkan fitur Ada_Event jika ada
        X_menu['Ada_Event'] = pivot_menu.iloc[:, 4]

        y_menu = pivot_menu.drop(columns=['Tanggal', 'Hari', 'Bulan', 'Is_Weekend', pivot_menu.columns[4]])

        model_menu = RandomForestRegressor(n_estimators=100, random_state=42)
        model_menu.fit(X_menu, y_menu)

        return model_omset, model_menu, y_menu.columns

    model_omset, model_menu, list_nama_menu = train_menu_forecasting_models(df_trx)

    # 2. FORM INPUT PARAMETER
    st.markdown("""
        <div class="chart-card">
            <h4 style="margin:0 0 15px 0; color:#3D2314; font-weight:800;">🗓️ Input Parameter Hari Operasional</h4>
        </div>
    """, unsafe_allow_html=True)
    
    col_in1, col_in2, col_in3 = st.columns(3)
    
    with col_in1:
        hari_dict = {"Senin": 0, "Selasa": 1, "Rabu": 2, "Kamis": 3, "Jumat": 4, "Sabtu": 5, "Minggu": 6}
        pilihan_hari = st.selectbox("Pilih Hari:", list(hari_dict.keys()), index=5)
        val_hari = hari_dict[pilihan_hari]
        val_is_weekend = 1 if val_hari >= 5 else 0

    with col_in2:
        bulan_dict = {
            "Januari": 1, "Februari": 2, "Maret": 3, "April": 4, "Mei": 5, "Juni": 6,
            "Juli": 7, "Agustus": 8, "September": 9, "Oktober": 10, "November": 11, "Desember": 12
        }
        pilihan_bulan = st.selectbox("Pilih Bulan:", list(bulan_dict.keys()), index=10)
        val_bulan = bulan_dict[pilihan_bulan]

    with col_in3:
        pilihan_event = st.radio("Apakah Ada Event / Live Music?", ["Tidak Ada Event", "Ada Event 🎉"])
        val_event = 1 if pilihan_event == "Ada Event 🎉" else 0

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. PROSES PREDIKSI ML OMASET & DETAIL PER MENU
    if st.button("🔮 Jalankan AI Demand & Menu Predictor"):
        input_data = np.array([[val_hari, val_bulan, val_is_weekend, val_event]])
        
        # Prediksi Total Omset
        pred_omset_rp = model_omset.predict(input_data)[0]

        # Prediksi Per Nama Menu
        pred_menu_arr = model_menu.predict(input_data)[0]

        df_result_menu = pd.DataFrame({
            'Nama Menu / Produk': list_nama_menu,
            'Estimasi Porsi Terjual': np.round(pred_menu_arr).astype(int)
        })

        # Gabungkan dengan Kategori Produk untuk tampilan rapi
        df_prod_cat = df_trx[['Nama_Produk', 'Nama_Kategori']].drop_duplicates()
        df_result_menu = pd.merge(df_result_menu, df_prod_cat, left_on='Nama Menu / Produk', right_on='Nama_Produk', how='left')

        # Filter hanya menu yang diprediksi laku (>= 1 porsi)
        df_predicted_active = df_result_menu[df_result_menu['Estimasi Porsi Terjual'] >= 1].sort_values(by='Estimasi Porsi Terjual', ascending=False)
        total_pred_porsi = df_result_menu['Estimasi Porsi Terjual'].sum()

        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.success(f"💰 **Estimasi Total Omset:** Rp {pred_omset_rp:,.0f}")
        with res_col2:
            st.info(f"☕ **Estimasi Total Porsi (Semua Menu):** {total_pred_porsi} Cup/Porsi")

        st.markdown("<br>", unsafe_allow_html=True)

        # Tampilkan Grafik & Tabel Prediksi Menu Terlaris
        col_res_left, col_res_right = st.columns([1.2, 0.8])

        with col_res_left:
            st.markdown("""
                <div class="chart-card">
                    <div class="chart-title">
                        <div class="chart-title-icon">📊</div>
                        <span>Top Menu Diprediksi Terlaris (Kuantitas Porsi)</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            top_10_pred = df_predicted_active.head(10)
            fig_pred_bar = px.bar(
                top_10_pred,
                x='Estimasi Porsi Terjual',
                y='Nama Menu / Produk',
                color='Nama_Kategori',
                orientation='h',
                title=""
            )
            fig_pred_bar.update_layout(
                plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=10, r=10, t=10, b=10),
                yaxis={'categoryorder':'total ascending'}
            )
            st.plotly_chart(fig_pred_bar, use_container_width=True)

        with col_res_right:
            st.markdown("""
                <div class="chart-card">
                    <div class="chart-title">
                        <div class="chart-title-icon">📋</div>
                        <span>Daftar Rincian Porsi Per Menu</span>
                    </div>
                </div>
            """, unsafe_allow_html=True)

            st.dataframe(
                df_predicted_active[['Nama Menu / Produk', 'Nama_Kategori', 'Estimasi Porsi Terjual']],
                use_container_width=True,
                height=340
            )

# ---------------------------------------------------------
# TAB 3: DATA LOGS TRANSAKSI
# ---------------------------------------------------------
elif menu == "📋 Data Transaksi Logs":
    st.markdown("""
        <div class="header-card">
            <div class="icon-box-header">📋</div>
            <div>
                <h2 style="margin:0; color:#3D2314; font-weight:800; font-size:24px;">Log Data Transaksi Himar Coffee</h2>
                <p style="margin:3px 0 0 0; color:#7A6555; font-size:13px;">Daftar mentah 6.000 data transaksi historis kedai.</p>
            </div>
        </div>
    """, unsafe_allow_html=True)
    st.dataframe(df_trx, use_container_width=True)