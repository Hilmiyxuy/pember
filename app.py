from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from pmdarima import auto_arima
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    root_mean_squared_error,
)

# -----------------------------------------------------------------------------
# Konfigurasi Halaman & Konstanta
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Kurs JISDOR • Auto-ARIMA",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_FILE = Path(__file__).parent / "Informasi Kurs Jisdor (1).xlsx"

PRIMARY_COLOR = "#0F766E"
ACCENT_COLOR = "#EA580C"
SLATE_COLOR = "#64748B"


# -----------------------------------------------------------------------------
# Custom CSS untuk Tampilan Modern & Profesional
# -----------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Menyuntikkan styling CSS kustom agar tampilan dashboard lebih rapi."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.4rem;
                padding-bottom: 2.5rem;
                max-width: 1280px;
            }
            .hero-banner {
                background: linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0F766E 100%);
                border-radius: 16px;
                padding: 1.65rem 2rem;
                color: #FFFFFF;
                margin-bottom: 1.25rem;
                box-shadow: 0 10px 25px -10px rgba(15, 23, 42, 0.35);
                border: 1px solid rgba(255, 255, 255, 0.12);
            }
            .hero-badge {
                display: inline-block;
                background: rgba(255, 255, 255, 0.14);
                border: 1px solid rgba(255, 255, 255, 0.22);
                color: #CCFBF1;
                font-size: 0.75rem;
                font-weight: 600;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                padding: 0.25rem 0.7rem;
                border-radius: 999px;
                margin-bottom: 0.65rem;
            }
            .hero-title {
                font-size: 1.85rem;
                font-weight: 700;
                line-height: 1.2;
                margin: 0 0 0.45rem 0;
                color: #FFFFFF;
            }
            .hero-subtitle {
                font-size: 0.96rem;
                color: #E2E8F0;
                margin: 0;
                max-width: 780px;
                line-height: 1.5;
            }
            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 14px;
                padding: 1rem 1.15rem;
                box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
                height: 100%;
            }
            .kpi-label {
                font-size: 0.78rem;
                font-weight: 600;
                color: #64748B;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }
            .kpi-value {
                font-size: 1.45rem;
                font-weight: 700;
                color: #0F172A;
                line-height: 1.25;
                margin-bottom: 0.35rem;
            }
            .kpi-sub {
                font-size: 0.8rem;
                color: #475569;
                display: flex;
                align-items: center;
                gap: 0.35rem;
                flex-wrap: wrap;
            }
            .pill {
                display: inline-block;
                padding: 0.14rem 0.5rem;
                border-radius: 999px;
                font-size: 0.75rem;
                font-weight: 600;
            }
            .pill-green {
                background: #DCFCE7;
                color: #166534;
            }
            .pill-orange {
                background: #FFEDD5;
                color: #9A3412;
            }
            .pill-blue {
                background: #E0F2FE;
                color: #075985;
            }
            .pill-slate {
                background: #F1F5F9;
                color: #334155;
            }
            .sidebar-brand {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 12px;
                padding: 0.85rem 1rem;
                margin-bottom: 1rem;
            }
            .sidebar-brand h3 {
                margin: 0 0 0.2rem 0;
                font-size: 1.05rem;
                color: #0F172A;
            }
            .sidebar-brand p {
                margin: 0;
                font-size: 0.8rem;
                color: #64748B;
            }
            .insight-box {
                background: #F0FDFA;
                border: 1px solid #99F6E4;
                border-left: 4px solid #0F766E;
                border-radius: 10px;
                padding: 0.85rem 1rem;
                color: #134E4A;
                font-size: 0.9rem;
                margin-top: 0.5rem;
            }
            [data-baseweb="tab-list"] {
                gap: 0.5rem;
                background-color: #FFFFFF;
                padding: 0.35rem;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
            }
            [data-baseweb="tab"] {
                border-radius: 8px;
                padding: 0.45rem 1rem;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Fungsi Helper Format & Preprocessing
# -----------------------------------------------------------------------------
def format_idr(value: float) -> str:
    """Memformat angka menjadi format Rupiah Indonesia (Rp 15.572,00)."""
    return f"Rp {value:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")


def parse_indonesian_number(series: pd.Series) -> pd.Series:
    """Mengonversi kolom angka format Indonesia (15.572,00) atau numerik ke float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")

    cleaned = series.astype(str).str.strip()
    has_comma = cleaned.str.contains(",", na=False)
    normalized = cleaned.where(
        ~has_comma,
        cleaned.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
    )
    return pd.to_numeric(normalized, errors="coerce")


def classify_mape(mape_value: float) -> tuple[str, str]:
    """Mengembalikan label interpretasi MAPE dan kelas pill CSS."""
    if mape_value < 10:
        return "Sangat Akurat (<10%)", "pill-green"
    if mape_value < 20:
        return "Akurat (10%–20%)", "pill-blue"
    if mape_value < 50:
        return "Cukup (20%–50%)", "pill-orange"
    return "Perlu Penyesuaian (>50%)", "pill-orange"


def render_kpi_card(label: str, value: str, sub_html: str) -> str:
    """Membuat markup HTML untuk satu kartu KPI."""
    return f"""
    <div class="kpi-card">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub_html}</div>
    </div>
    """


@st.cache_data(show_spinner=False)
def load_excel_raw(file_bytes: bytes, is_jisdor: bool) -> pd.DataFrame:
    """Membaca file Excel mentah dari bytes."""
    buffer = BytesIO(file_bytes)
    if is_jisdor:
        return pd.read_excel(buffer, sheet_name="Informasi Kurs Jisdor", skiprows=4)
    return pd.read_excel(buffer)


@st.cache_resource(show_spinner=False)
def train_arima_model(train_values: np.ndarray):
    """Melatih model Auto-ARIMA tanpa komponen musiman."""
    return auto_arima(
        train_values,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
    )


def convert_df_to_excel(df: pd.DataFrame) -> bytes:
    """Mengonversi DataFrame hasil prediksi ke file Excel (.xlsx) dalam memori."""
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Prediksi JISDOR")
    return output.getvalue()


# -----------------------------------------------------------------------------
# Fungsi Visualisasi Interaktif (Plotly)
# -----------------------------------------------------------------------------
def build_forecast_chart(
    history_series: pd.Series,
    df_forecast: pd.DataFrame,
    lookback_days: int,
) -> go.Figure:
    """Membangun grafik interaktif historis + prediksi + confidence interval 95%."""
    hist = history_series.iloc[-lookback_days:] if lookback_days > 0 else history_series

    fig = go.Figure()

    # Data historis
    fig.add_trace(
        go.Scatter(
            x=hist.index,
            y=hist.values,
            mode="lines",
            name="Data Aktual",
            line=dict(color=PRIMARY_COLOR, width=2.4),
            hovertemplate="<b>Aktual</b>: Rp %{y:,.2f}<extra></extra>",
        )
    )

    # Garis penghubung halus dari titik aktual terakhir ke titik prediksi pertama
    fig.add_trace(
        go.Scatter(
            x=[hist.index[-1], df_forecast["Tanggal"].iloc[0]],
            y=[hist.iloc[-1], df_forecast["Prediksi Kurs"].iloc[0]],
            mode="lines",
            line=dict(color=ACCENT_COLOR, width=1.8, dash="dot"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    # Confidence interval 95% (atas & bawah)
    fig.add_trace(
        go.Scatter(
            x=df_forecast["Tanggal"],
            y=df_forecast["Batas Atas (95%)"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hovertemplate="Batas Atas 95%: Rp %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_forecast["Tanggal"],
            y=df_forecast["Batas Bawah (95%)"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(234, 88, 12, 0.15)",
            name="Confidence Interval 95%",
            hovertemplate="Batas Bawah 95%: Rp %{y:,.2f}<extra></extra>",
        )
    )

    # Garis prediksi
    fig.add_trace(
        go.Scatter(
            x=df_forecast["Tanggal"],
            y=df_forecast["Prediksi Kurs"],
            mode="lines+markers",
            name="Prediksi Auto-ARIMA",
            line=dict(color=ACCENT_COLOR, width=2.6, dash="dash"),
            marker=dict(size=6, color=ACCENT_COLOR, line=dict(width=1.2, color="#FFFFFF")),
            hovertemplate="<b>Prediksi</b>: Rp %{y:,.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=440,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=48, b=12),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(255,255,255,0.8)",
        ),
        xaxis=dict(
            title="Tanggal",
            showgrid=True,
            gridcolor="#F1F5F9",
        ),
        yaxis=dict(
            title="Kurs (IDR / USD)",
            showgrid=True,
            gridcolor="#E2E8F0",
            tickprefix="Rp ",
            separatethousands=True,
        ),
    )
    return fig


def build_backtest_chart(
    train: pd.Series,
    test: pd.Series,
    test_pred: np.ndarray,
) -> go.Figure:
    """Membangun grafik perbandingan Data Latih, Data Uji Aktual, dan Prediksi Uji."""
    train_tail = train.iloc[-90:]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=train_tail.index,
            y=train_tail.values,
            mode="lines",
            name="Data Latih (90 Hari Terakhir)",
            line=dict(color="#94A3B8", width=1.8),
            hovertemplate="Latih: Rp %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test.index,
            y=test.values,
            mode="lines",
            name="Data Uji (Aktual)",
            line=dict(color=PRIMARY_COLOR, width=2.4),
            hovertemplate="<b>Aktual Uji</b>: Rp %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test.index,
            y=test_pred,
            mode="lines",
            name="Prediksi Model pada Data Uji",
            line=dict(color=ACCENT_COLOR, width=2.3, dash="dash"),
            hovertemplate="<b>Prediksi Uji</b>: Rp %{y:,.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_white",
        height=400,
        hovermode="x unified",
        margin=dict(l=12, r=12, t=48, b=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        xaxis=dict(title="Tanggal", showgrid=True, gridcolor="#F1F5F9"),
        yaxis=dict(
            title="Kurs (IDR / USD)",
            showgrid=True,
            gridcolor="#E2E8F0",
            tickprefix="Rp ",
            separatethousands=True,
        ),
    )
    return fig


def build_history_chart(series: pd.Series) -> go.Figure:
    """Membangun grafik keseluruhan data historis dengan range selector."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=series.values,
            mode="lines",
            name="Kurs Historis",
            line=dict(color=PRIMARY_COLOR, width=2),
            fill="tozeroy",
            fillcolor="rgba(15, 118, 110, 0.08)",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Kurs: Rp %{y:,.2f}<extra></extra>",
        )
    )

    min_y = float(series.min())
    max_y = float(series.max())
    pad = max((max_y - min_y) * 0.08, 50.0)

    fig.update_layout(
        template="plotly_white",
        height=410,
        margin=dict(l=12, r=12, t=50, b=12),
        xaxis=dict(
            rangeselector=dict(
                buttons=[
                    dict(count=1, label="1B", step="month", stepmode="backward"),
                    dict(count=3, label="3B", step="month", stepmode="backward"),
                    dict(count=6, label="6B", step="month", stepmode="backward"),
                    dict(count=1, label="1T", step="year", stepmode="backward"),
                    dict(step="all", label="Semua"),
                ],
                bgcolor="#F1F5F9",
                activecolor="#0F766E",
            ),
            rangeslider=dict(visible=True, thickness=0.06),
            type="date",
        ),
        yaxis=dict(
            title="Kurs (IDR / USD)",
            range=[min_y - pad, max_y + pad],
            gridcolor="#E2E8F0",
            tickprefix="Rp ",
            separatethousands=True,
        ),
    )
    return fig


# -----------------------------------------------------------------------------
# Render Utama Aplikasi
# -----------------------------------------------------------------------------
inject_custom_css()

# Hero Header
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge">Peramalan Bisnis • Time Series Auto-ARIMA</div>
        <h1 class="hero-title">Dashboard Prediksi Kurs USD/IDR (JISDOR)</h1>
        <p class="hero-subtitle">
            Analisis tren historis, evaluasi akurasi model (backtesting), dan proyeksi nilai tukar
            USD terhadap Rupiah berbasis data JISDOR Bank Indonesia secara interaktif.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Sidebar
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h3>💱 Panel Kontrol</h3>
            <p>Atur sumber data & parameter model ARIMA</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    has_sample = SAMPLE_FILE.exists()
    data_source = "Upload File Excel (.xlsx)"
    if has_sample:
        data_source = st.radio(
            "Sumber Data",
            options=["Data Sampel Bawaan (JISDOR BI)", "Upload File Excel (.xlsx)"],
            index=0,
        )

    uploaded_file = None
    if data_source == "Upload File Excel (.xlsx)":
        uploaded_file = st.file_uploader("Upload file Excel (.xlsx)", type=["xlsx"])
        is_jisdor = st.checkbox("Format asli Kurs JISDOR (BI)", value=True)
    else:
        is_jisdor = True

    st.divider()
    st.subheader("Parameter Peramalan")
    n_forecast = st.slider(
        "Horizon Prediksi (hari kerja)",
        min_value=1,
        max_value=30,
        value=10,
        help="Jumlah hari kerja ke depan yang ingin diramalkan.",
    )
    train_size_pct = st.slider(
        "Persentase Data Latih (%)",
        min_value=60,
        max_value=90,
        value=80,
        help="Proporsi data historis untuk melatih model saat evaluasi.",
    )
    lookback_label = st.selectbox(
        "Tampilan Histori di Grafik",
        options=["30 Hari Terakhir", "60 Hari Terakhir", "120 Hari Terakhir", "Semua Data"],
        index=1,
    )
    lookback_map = {
        "30 Hari Terakhir": 30,
        "60 Hari Terakhir": 60,
        "120 Hari Terakhir": 120,
        "Semua Data": 0,
    }
    lookback_days = lookback_map[lookback_label]

    with st.expander("ℹ️ Tentang Metodologi"):
        st.caption(
            """
            - **Auto-ARIMA** memilih ordo `(p, d, q)` terbaik berdasarkan kriteria AIC.
            - **MAPE** mengukur rata-rata persentase galat prediksi pada data uji.
            - **RMSE** mengukur akar rata-rata kuadrat galat dalam satuan Rupiah.
            """
        )

# Menentukan file bytes aktif
active_bytes = None
active_filename = None
using_sample = False

if data_source == "Data Sampel Bawaan (JISDOR BI)" and has_sample:
    active_bytes = SAMPLE_FILE.read_bytes()
    active_filename = SAMPLE_FILE.name
    using_sample = True
elif uploaded_file is not None:
    active_bytes = uploaded_file.getvalue()
    active_filename = uploaded_file.name

# Empty state jika belum ada file yang diupload
if active_bytes is None:
    st.info("👈 Unggah file Excel (`.xlsx`) di panel sebelah kiri untuk memulai peramalan.")

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### 1. Data Fleksibel")
            st.write(
                "Mendukung format resmi **Kurs JISDOR Bank Indonesia** secara otomatis maupun file Excel tabel umum."
            )
    with c2:
        with st.container(border=True):
            st.markdown("#### 2. Auto-ARIMA & Evaluasi")
            st.write(
                "Menentukan parameter `(p, d, q)` optimal dan menghitung metrik akurasi **MAPE**, **RMSE**, serta **MAE**."
            )
    with c3:
        with st.container(border=True):
            st.markdown("#### 3. Visualisasi & Ekspor")
            st.write(
                "Grafik interaktif dengan **Confidence Interval 95%** dan tombol unduh hasil ke format **CSV** atau **Excel**."
            )
    st.stop()

# Banner info sumber data aktif
if using_sample:
    st.caption(
        f"📂 **Mode Demo Aktif:** Menampilkan data bawaan `{active_filename}`. "
        "Pilih *Upload File Excel (.xlsx)* di sidebar jika ingin memakai dataset Anda sendiri."
    )
else:
    st.caption(f"📂 **Dataset Aktif:** `{active_filename}`")

# -----------------------------------------------------------------------------
# Load & Preprocessing Data
# -----------------------------------------------------------------------------
try:
    raw_df = load_excel_raw(active_bytes, is_jisdor)
except Exception as exc:
    st.error(
        f"Gagal membaca file Excel (`{exc}`). Pastikan format file dan nama sheet sesuai."
    )
    st.stop()

if is_jisdor:
    expected_cols = {"NO", "Tanggal", "Kurs"}
    if not expected_cols.issubset(set(raw_df.columns)):
        st.error(
            "Kolom `NO`, `Tanggal`, `Kurs` tidak ditemukan pada sheet `Informasi Kurs Jisdor`. "
            "Coba hilangkan centang **Format asli Kurs JISDOR (BI)** di sidebar untuk memilih kolom secara manual."
        )
        st.stop()

    df = raw_df[["NO", "Tanggal", "Kurs"]].dropna(subset=["Tanggal", "Kurs"]).copy()
    parsed_dates = pd.to_datetime(
        df["Tanggal"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce"
    )
    if parsed_dates.isna().all():
        parsed_dates = pd.to_datetime(df["Tanggal"], errors="coerce")

    df["Tanggal"] = parsed_dates
    df["Kurs_USD"] = parse_indonesian_number(df["Kurs"])
    df = df.dropna(subset=["Tanggal", "Kurs_USD"])

    data = df[["Tanggal", "Kurs_USD"]].sort_values(by="Tanggal").set_index("Tanggal")
    value_col = "Kurs_USD"
else:
    cols = raw_df.columns.tolist()
    if len(cols) < 2:
        st.error("File Excel minimal harus memiliki 2 kolom (Tanggal dan Nilai Kurs).")
        st.stop()

    with st.container(border=True):
        st.markdown("**Pemetaan Kolom Dataset**")
        col1, col2 = st.columns(2)
        with col1:
            date_col = st.selectbox("Pilih Kolom Tanggal", cols, index=0)
        with col2:
            value_col = st.selectbox(
                "Pilih Kolom Kurs / Nilai", cols, index=min(1, len(cols) - 1)
            )

    data = raw_df[[date_col, value_col]].copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[value_col] = parse_indonesian_number(data[value_col])
    data = data.dropna().sort_values(by=date_col).set_index(date_col)
    df = data.reset_index()

if len(data) < 15:
    st.warning("Jumlah data valid terlalu sedikit (minimal 15 baris) untuk melatih model ARIMA.")
    st.stop()

# -----------------------------------------------------------------------------
# Split Data, Pelatihan Model, Evaluasi, & Peramalan
# -----------------------------------------------------------------------------
split_idx = int(len(data) * (train_size_pct / 100))
split_idx = max(5, min(split_idx, len(data) - 1))
train = data[value_col].iloc[:split_idx]
test = data[value_col].iloc[split_idx:]

with st.spinner("Sedang mengoptimalkan model Auto-ARIMA..."):
    eval_model = train_arima_model(train.values)
    full_model = train_arima_model(data[value_col].values)

test_pred = eval_model.predict(n_periods=len(test))
mape = mean_absolute_percentage_error(test, test_pred) * 100
rmse = root_mean_squared_error(test, test_pred)
mae = mean_absolute_error(test, test_pred)

forecast_values, conf_int = full_model.predict(n_periods=n_forecast, return_conf_int=True)
last_date = data.index[-1]
forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

last_actual = float(data[value_col].iloc[-1])
prev_actual = float(data[value_col].iloc[-2])
daily_diff = last_actual - prev_actual
daily_pct = (daily_diff / prev_actual) * 100

final_forecast = float(forecast_values[-1])
fc_diff = final_forecast - last_actual
fc_pct = (fc_diff / last_actual) * 100

df_forecast = pd.DataFrame(
    {
        "Hari Ke-": np.arange(1, n_forecast + 1),
        "Tanggal": forecast_dates,
        "Prediksi Kurs": np.round(forecast_values, 2),
        "Batas Bawah (95%)": np.round(conf_int[:, 0], 2),
        "Batas Atas (95%)": np.round(conf_int[:, 1], 2),
        "Perubahan (%)": np.round(((forecast_values - last_actual) / last_actual) * 100, 2),
    }
)

# -----------------------------------------------------------------------------
# KPI Cards Ringkasan Utama
# -----------------------------------------------------------------------------
mape_label, mape_pill_cls = classify_mape(mape)
daily_arrow = "▲" if daily_diff >= 0 else "▼"
daily_pill_cls = "pill-orange" if daily_diff >= 0 else "pill-green"

fc_arrow = "▲" if fc_diff >= 0 else "▼"
fc_pill_cls = "pill-orange" if fc_diff >= 0 else "pill-green"

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        render_kpi_card(
            "Kurs Terakhir",
            format_idr(last_actual),
            f'<span class="pill {daily_pill_cls}">{daily_arrow} {daily_pct:+.2f}%</span> '
            f'<span>per {last_date.strftime("%d %b %Y")}</span>',
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        render_kpi_card(
            f"Proyeksi Hari Ke-{n_forecast}",
            format_idr(final_forecast),
            f'<span class="pill {fc_pill_cls}">{fc_arrow} {fc_pct:+.2f}%</span> '
            f'<span>target {forecast_dates[-1].strftime("%d %b %Y")}</span>',
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        render_kpi_card(
            "Model Optimal",
            f"ARIMA{full_model.order}",
            f'<span class="pill pill-blue">Auto-ARIMA</span> '
            f'<span>{len(data):,} observasi</span>',
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        render_kpi_card(
            "Akurasi Uji (MAPE)",
            f"{mape:.2f}%",
            f'<span class="pill {mape_pill_cls}">{mape_label}</span> '
            f'<span>RMSE {format_idr(rmse)}</span>',
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Konten Utama Berbasis Tabs
# -----------------------------------------------------------------------------
tab_forecast, tab_eval, tab_data = st.tabs(
    ["📈 Peramalan & Tren", "🎯 Evaluasi Model", "📋 Data Historis"]
)

with tab_forecast:
    with st.container(border=True):
        st.subheader(f"Proyeksi Kurs {n_forecast} Hari Kerja ke Depan")
        fig_forecast = build_forecast_chart(data[value_col], df_forecast, lookback_days)
        st.plotly_chart(fig_forecast, use_container_width=True)

        fc_min = float(df_forecast["Prediksi Kurs"].min())
        fc_max = float(df_forecast["Prediksi Kurs"].max())
        trend_word = "cenderung menguat (USD naik)" if fc_diff >= 0 else "cenderung melemah (USD turun)"
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Ringkasan Proyeksi:</strong> Selama <b>{n_forecast} hari kerja</b> ke depan,
                model <b>ARIMA{full_model.order}</b> memproyeksikan nilai tukar USD/IDR {trend_word}
                menuju <b>{format_idr(final_forecast)}</b> ({fc_pct:+.2f}% dibanding kurs terakhir),
                dengan rentang prediksi antara <b>{format_idr(fc_min)}</b> hingga <b>{format_idr(fc_max)}</b>.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        header_left, header_right = st.columns([3, 2])
        with header_left:
            st.subheader("Tabel Hasil Peramalan")
        with header_right:
            dl_col1, dl_col2 = st.columns(2)
            csv_bytes = df_forecast.to_csv(index=False).encode("utf-8")
            xlsx_bytes = convert_df_to_excel(df_forecast)
            with dl_col1:
                st.download_button(
                    label="⬇️ Unduh CSV",
                    data=csv_bytes,
                    file_name="hasil_prediksi_jisdor.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            with dl_col2:
                st.download_button(
                    label="⬇️ Unduh Excel",
                    data=xlsx_bytes,
                    file_name="hasil_prediksi_jisdor.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

        df_display = df_forecast.copy()
        df_display["Hari Ke-"] = df_display["Hari Ke-"].apply(lambda x: f"H+{x}")
        df_display["Tanggal"] = df_display["Tanggal"].dt.strftime("%d %b %Y")
        for col in ["Prediksi Kurs", "Batas Bawah (95%)", "Batas Atas (95%)"]:
            df_display[col] = df_display[col].apply(format_idr)
        df_display["Perubahan (%)"] = df_display["Perubahan (%)"].apply(lambda x: f"{x:+.2f}%")
        st.dataframe(
            df_display,
            use_container_width=True,
            hide_index=True,
        )

with tab_eval:
    with st.container(border=True):
        st.subheader("Visualisasi Backtesting (Data Latih vs Data Uji)")
        st.caption(
            f"Pembagian data: **{len(train):,} hari** data latih ({train_size_pct}%) "
            f"dan **{len(test):,} hari** data uji ({100 - train_size_pct}%)."
        )
        fig_backtest = build_backtest_chart(train, test, test_pred)
        st.plotly_chart(fig_backtest, use_container_width=True)

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        with st.container(border=True):
            st.metric("MAPE (Data Uji)", f"{mape:.2f}%", help="Mean Absolute Percentage Error")
    with e2:
        with st.container(border=True):
            st.metric("RMSE (Data Uji)", format_idr(rmse), help="Root Mean Squared Error")
    with e3:
        with st.container(border=True):
            st.metric("MAE (Data Uji)", format_idr(mae), help="Mean Absolute Error")
    with e4:
        aic_val = eval_model.aic() if hasattr(eval_model, "aic") else None
        with st.container(border=True):
            st.metric(
                "Ordo Model Uji",
                f"ARIMA{eval_model.order}",
                delta=f"AIC: {aic_val:,.1f}" if aic_val is not None else None,
                delta_color="off",
            )

with tab_data:
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        with st.container(border=True):
            st.metric("Total Observasi", f"{len(data):,} hari")
    with s2:
        with st.container(border=True):
            st.metric("Kurs Terendah", format_idr(float(data[value_col].min())))
    with s3:
        with st.container(border=True):
            st.metric("Kurs Tertinggi", format_idr(float(data[value_col].max())))
    with s4:
        with st.container(border=True):
            st.metric("Rata-rata Kurs", format_idr(float(data[value_col].mean())))

    with st.container(border=True):
        st.subheader("Tren Lengkap Data Historis")
        fig_hist = build_history_chart(data[value_col])
        st.plotly_chart(fig_hist, use_container_width=True)

    with st.container(border=True):
        st.subheader("Pratinjau Data Terbaru")
        preview_df = data[[value_col]].sort_index(ascending=False).reset_index()
        preview_df.columns = ["Tanggal", "Kurs (IDR)"]
        preview_df["Tanggal"] = preview_df["Tanggal"].dt.strftime("%d %b %Y")
        preview_df["Kurs (IDR)"] = preview_df["Kurs (IDR)"].apply(format_idr)
        st.dataframe(
            preview_df.head(50),
            use_container_width=True,
            hide_index=True,
        )
