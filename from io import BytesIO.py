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
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, pacf

# -----------------------------------------------------------------------------
# Konfigurasi Halaman & Konstanta
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Prediksi Kurs JISDOR • Auto-ARIMA",
    page_icon="💱",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_FILE = Path(__file__).parent / "Informasi Kurs Jisdor (1).xlsx"

PRIMARY_COLOR = "#0F766E"
DARK_SLATE = "#0F172A"
ACCENT_COLOR = "#EA580C"
BLUE_COLOR = "#0284C7"
SLATE_COLOR = "#64748B"


# -----------------------------------------------------------------------------
# Custom CSS untuk Tampilan Modern, Rapi, & Siap Presentasi
# -----------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Menyuntikkan styling CSS kustom agar tampilan dashboard lebih profesional."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.25rem;
                padding-bottom: 2.5rem;
                max-width: 1320px;
            }
            .hero-banner {
                background: linear-gradient(135deg, #0F172A 0%, #115E59 55%, #0F766E 100%);
                border-radius: 18px;
                padding: 1.75rem 2rem;
                color: #FFFFFF;
                margin-bottom: 1.25rem;
                box-shadow: 0 12px 28px -12px rgba(15, 23, 42, 0.42);
                border: 1px solid rgba(255, 255, 255, 0.14);
            }
            .hero-badge {
                display: inline-block;
                background: rgba(255, 255, 255, 0.14);
                border: 1px solid rgba(255, 255, 255, 0.25);
                color: #CCFBF1;
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                padding: 0.26rem 0.75rem;
                border-radius: 999px;
                margin-bottom: 0.7rem;
            }
            .hero-title {
                font-size: 1.95rem;
                font-weight: 800;
                line-height: 1.2;
                margin: 0 0 0.5rem 0;
                color: #FFFFFF;
            }
            .hero-subtitle {
                font-size: 0.96rem;
                color: #E2E8F0;
                margin: 0 0 1rem 0;
                max-width: 820px;
                line-height: 1.55;
            }
            .hero-pillars {
                display: flex;
                flex-wrap: wrap;
                gap: 0.5rem;
            }
            .hero-chip {
                background: rgba(15, 23, 42, 0.35);
                border: 1px solid rgba(255, 255, 255, 0.18);
                color: #F8FAFC;
                font-size: 0.8rem;
                font-weight: 500;
                padding: 0.3rem 0.75rem;
                border-radius: 8px;
            }
            .kpi-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid #0F766E;
                border-radius: 14px;
                padding: 1rem 1.15rem;
                box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
                height: 100%;
            }
            .kpi-card.accent {
                border-top-color: #EA580C;
            }
            .kpi-card.blue {
                border-top-color: #0284C7;
            }
            .kpi-card.green {
                border-top-color: #16A34A;
            }
            .kpi-label {
                font-size: 0.76rem;
                font-weight: 700;
                color: #64748B;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 0.35rem;
            }
            .kpi-value {
                font-size: 1.48rem;
                font-weight: 800;
                color: #0F172A;
                line-height: 1.25;
                margin-bottom: 0.4rem;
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
                padding: 0.15rem 0.55rem;
                border-radius: 999px;
                font-size: 0.74rem;
                font-weight: 700;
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
                background: linear-gradient(135deg, #F8FAFC 0%, #F0FDFA 100%);
                border: 1px solid #CCFBF1;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                margin-bottom: 1rem;
            }
            .sidebar-brand h3 {
                margin: 0 0 0.25rem 0;
                font-size: 1.05rem;
                color: #0F172A;
            }
            .sidebar-brand p {
                margin: 0;
                font-size: 0.8rem;
                color: #475569;
            }
            .insight-box {
                background: #F0FDFA;
                border: 1px solid #99F6E4;
                border-left: 5px solid #0F766E;
                border-radius: 10px;
                padding: 0.95rem 1.1rem;
                color: #134E4A;
                font-size: 0.92rem;
                line-height: 1.55;
                margin-top: 0.65rem;
            }
            .explain-box {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-left: 5px solid #0284C7;
                border-radius: 10px;
                padding: 0.95rem 1.1rem;
                color: #1E293B;
                font-size: 0.91rem;
                line-height: 1.6;
                margin-top: 0.5rem;
            }
            .script-box {
                background: #FFFBEB;
                border: 1px solid #FDE68A;
                border-left: 5px solid #D97706;
                border-radius: 10px;
                padding: 1rem 1.15rem;
                color: #78350F;
                font-size: 0.94rem;
                line-height: 1.65;
            }
            [data-baseweb="tab-list"] {
                gap: 0.45rem;
                background-color: #FFFFFF;
                padding: 0.35rem;
                border-radius: 12px;
                border: 1px solid #E2E8F0;
            }
            [data-baseweb="tab"] {
                border-radius: 8px;
                padding: 0.48rem 0.95rem;
                font-weight: 600;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Fungsi Helper Format, Statistik, & Preprocessing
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


def render_kpi_card(label: str, value: str, sub_html: str, variant: str = "") -> str:
    """Membuat markup HTML untuk satu kartu KPI."""
    cls = f"kpi-card {variant}".strip()
    return f"""
    <div class="{cls}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{sub_html}</div>
    </div>
    """


def run_adf_test(values: np.ndarray) -> dict | None:
    """Menjalankan uji stasioneritas Augmented Dickey-Fuller (ADF)."""
    clean = np.asarray(values, dtype=float)
    clean = clean[~np.isnan(clean)]
    if len(clean) < 12 or np.allclose(clean, clean[0]):
        return None
    try:
        stat, pvalue, usedlag, nobs, crit_vals, _ = adfuller(clean, autolag="AIC")
        return {
            "stat": float(stat),
            "pvalue": float(pvalue),
            "usedlag": int(usedlag),
            "nobs": int(nobs),
            "crit_5pct": float(crit_vals["5%"]),
            "is_stationary": bool(pvalue < 0.05),
        }
    except Exception:
        return None


def describe_arima_order(order: tuple[int, int, int]) -> tuple[str, str, str]:
    """Membuat penjelasan bahasa Indonesia untuk masing-masing parameter p, d, q."""
    p, d, q = order
    p_desc = (
        "Tidak menggunakan lag nilai historis secara langsung (AR = 0); pola sudah cukup terwakili oleh komponen differencing dan error sebelumnya."
        if p == 0
        else f"Menggunakan {p} hari sebelumnya sebagai prediktor langsung (AutoRegressive lag {p})."
    )
    d_desc = (
        "Data asli sudah stasioner tanpa perlu differencing (d = 0)."
        if d == 0
        else f"Dilakukan {d} kali differencing (selisih nilai hari ke-t dikurangi hari sebelumnya) agar tren data menjadi stasioner."
    )
    q_desc = (
        "Tidak menggunakan koreksi error masa lalu (MA = 0)."
        if q == 0
        else f"Memanfaatkan {q} lag error prediksi sebelumnya (Moving Average) untuk meredam gejolak jangka pendek."
    )
    return p_desc, d_desc, q_desc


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
            fillcolor="rgba(234, 88, 12, 0.16)",
            name="Confidence Interval 95%",
            hovertemplate="Batas Bawah 95%: Rp %{y:,.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_forecast["Tanggal"],
            y=df_forecast["Prediksi Kurs"],
            mode="lines+markers",
            name="Prediksi Auto-ARIMA",
            line=dict(color=ACCENT_COLOR, width=2.7, dash="dash"),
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
            bgcolor="rgba(255,255,255,0.85)",
        ),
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


def build_corr_chart(values: np.ndarray, is_pacf: bool = False) -> go.Figure:
    """Membangun grafik batang ACF atau PACF (lag 1 s.d. N) beserta batas signifikansi 95%."""
    clean = np.asarray(values, dtype=float)
    clean = clean[~np.isnan(clean)]
    nlags = min(20, max(2, len(clean) // 4))

    try:
        corr = (
            pacf(clean, nlags=nlags, method="ywm")
            if is_pacf
            else acf(clean, nlags=nlags, fft=False)
        )
    except Exception:
        corr = np.zeros(nlags + 1)

    lags = np.arange(1, len(corr))
    corr_vals = corr[1:]
    conf = 1.96 / np.sqrt(max(1, len(clean)))
    bar_colors = [ACCENT_COLOR if abs(v) > conf else PRIMARY_COLOR for v in corr_vals]

    fig = go.Figure()
    fig.add_hrect(
        y0=-conf,
        y1=conf,
        fillcolor="rgba(2, 132, 199, 0.10)",
        line_width=0,
    )
    fig.add_hline(y=conf, line_dash="dash", line_color=BLUE_COLOR, line_width=1.2)
    fig.add_hline(y=-conf, line_dash="dash", line_color=BLUE_COLOR, line_width=1.2)
    fig.add_hline(y=0, line_color="#94A3B8", line_width=1)

    fig.add_trace(
        go.Bar(
            x=lags,
            y=corr_vals,
            marker_color=bar_colors,
            name="PACF" if is_pacf else "ACF",
            hovertemplate="Lag %{x}: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=10, t=36, b=10),
        title=dict(
            text=("PACF (Partial Autocorrelation)" if is_pacf else "ACF (Autocorrelation)")
            + " • Data Stasioner",
            font=dict(size=14),
        ),
        xaxis=dict(title="Lag", dtick=2, gridcolor="#F1F5F9"),
        yaxis=dict(title="Korelasi", range=[-1.05, 1.05], gridcolor="#E2E8F0"),
        showlegend=False,
    )
    return fig


def build_residual_charts(resid_dates: pd.DatetimeIndex, resid_vals: np.ndarray) -> tuple[go.Figure, go.Figure]:
    """Membangun grafik deret waktu residual dan histogram distribusi error."""
    fig_line = go.Figure()
    fig_line.add_trace(
        go.Scatter(
            x=resid_dates,
            y=resid_vals,
            mode="lines",
            line=dict(color=BLUE_COLOR, width=1.6),
            name="Residual",
            hovertemplate="<b>%{x|%d %b %Y}</b><br>Error: Rp %{y:,.2f}<extra></extra>",
        )
    )
    fig_line.add_hline(y=0, line_dash="dash", line_color=ACCENT_COLOR, line_width=1.4)
    fig_line.update_layout(
        template="plotly_white",
        height=290,
        margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text="Pergerakan Residual (Error) Sepanjang Waktu", font=dict(size=14)),
        xaxis=dict(title="Tanggal", gridcolor="#F1F5F9"),
        yaxis=dict(title="Residual (Rp)", gridcolor="#E2E8F0"),
        showlegend=False,
    )

    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Histogram(
            x=resid_vals,
            nbinsx=30,
            marker_color=PRIMARY_COLOR,
            opacity=0.85,
            name="Distribusi Residual",
        )
    )
    fig_hist.add_vline(x=0, line_dash="dash", line_color=ACCENT_COLOR, line_width=1.4)
    fig_hist.update_layout(
        template="plotly_white",
        height=290,
        margin=dict(l=10, r=10, t=36, b=10),
        title=dict(text="Sebaran Residual (Ideal: Simetris di Sekitar 0)", font=dict(size=14)),
        xaxis=dict(title="Nilai Error (Rp)", gridcolor="#F1F5F9"),
        yaxis=dict(title="Frekuensi", gridcolor="#E2E8F0"),
        showlegend=False,
    )
    return fig_line, fig_hist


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
            Sistem pendukung keputusan berbasis data kurs JISDOR Bank Indonesia untuk menganalisis
            tren historis, menguji kelayakan model statistik (ADF, ACF/PACF, Backtesting), dan
            memproyeksikan nilai tukar masa depan beserta rentang ketidakpastiannya.
        </p>
        <div class="hero-pillars">
            <span class="hero-chip">1. Eksplorasi Data Historis</span>
            <span class="hero-chip">2. Uji Stasioneritas &amp; Diagnostik ARIMA</span>
            <span class="hero-chip">3. Evaluasi Akurasi (MAPE / RMSE / MAE)</span>
            <span class="hero-chip">4. Proyeksi &amp; Ekspor Laporan</span>
        </div>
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
            <p>Atur dataset &amp; parameter peramalan Auto-ARIMA</p>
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
        help="Proporsi data historis untuk melatih model saat evaluasi (sisanya untuk data uji).",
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

    with st.expander("ℹ️ Ringkasan Rumus & Metrik"):
        st.caption(
            """
            - **ARIMA(p, d, q):** `p` = lag AR, `d` = jumlah differencing agar stasioner, `q` = lag Moving Average.
            - **AIC / BIC:** Kriteria pemilih model terbaik (semakin kecil semakin efisien).
            - **MAPE:** Rata-rata % kesalahan prediksi (`<10%` = Sangat Akurat).
            - **RMSE & MAE:** Rata-rata besaran error dalam satuan Rupiah.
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

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        with st.container(border=True):
            st.markdown("#### 1. Data Fleksibel")
            st.write("Mendukung format resmi **Kurs JISDOR BI** maupun Excel umum.")
    with c2:
        with st.container(border=True):
            st.markdown("#### 2. Uji Diagnostik")
            st.write("Dilengkapi **Uji ADF**, grafik **ACF/PACF**, dan uji **Ljung-Box**.")
    with c3:
        with st.container(border=True):
            st.markdown("#### 3. Backtesting")
            st.write("Evaluasi objektif menggunakan **MAPE**, **RMSE**, **MAE**, dan **AIC**.")
    with c4:
        with st.container(border=True):
            st.markdown("#### 4. Siap Presentasi")
            st.write("Dilengkapi tab **Panduan Presentasi** otomatis & ekspor **CSV/Excel**.")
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
# Split Data, Pelatihan Model, Evaluasi, Diagnostik, & Peramalan
# -----------------------------------------------------------------------------
split_idx = int(len(data) * (train_size_pct / 100))
split_idx = max(5, min(split_idx, len(data) - 1))
train = data[value_col].iloc[:split_idx]
test = data[value_col].iloc[split_idx:]

with st.spinner("Sedang mengoptimalkan model Auto-ARIMA dan menghitung diagnostik..."):
    eval_model = train_arima_model(train.values)
    full_model = train_arima_model(data[value_col].values)

test_pred = eval_model.predict(n_periods=len(test))
mape = mean_absolute_percentage_error(test, test_pred) * 100
rmse = root_mean_squared_error(test, test_pred)
mae = mean_absolute_error(test, test_pred)

forecast_values, conf_int = full_model.predict(n_periods=n_forecast, return_conf_int=True)
last_date = data.index[-1]
first_date = data.index[0]
forecast_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=n_forecast)

last_actual = float(data[value_col].iloc[-1])
prev_actual = float(data[value_col].iloc[-2])
daily_diff = last_actual - prev_actual
daily_pct = (daily_diff / prev_actual) * 100

final_forecast = float(forecast_values[-1])
fc_diff = final_forecast - last_actual
fc_pct = (fc_diff / last_actual) * 100

# Diagnostik Statistik
p_ord, d_ord, q_ord = full_model.order
diff_order_for_check = max(1, d_ord)
stationary_vals = (
    data[value_col].values if d_ord == 0 else np.diff(data[value_col].values, n=d_ord)
)
adf_level = run_adf_test(data[value_col].values)
adf_diff = run_adf_test(np.diff(data[value_col].values, n=diff_order_for_check))

try:
    resid_raw = np.asarray(full_model.resid(), dtype=float)
    resid_vals = resid_raw[~np.isnan(resid_raw)]
except Exception:
    resid_vals = np.array([], dtype=float)
resid_dates = data.index[-len(resid_vals):] if len(resid_vals) > 0 else data.index[:0]

lb_pvalue = None
if len(resid_vals) > 6:
    try:
        lb_lag = min(10, max(1, len(resid_vals) // 5))
        lb_df = acorr_ljungbox(resid_vals, lags=[lb_lag], return_df=True)
        lb_pvalue = float(lb_df["lb_pvalue"].iloc[0])
    except Exception:
        lb_pvalue = None

full_aic = full_model.aic() if hasattr(full_model, "aic") else None
full_bic = full_model.bic() if hasattr(full_model, "bic") else None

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
            variant="",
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
            variant="accent",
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
            variant="blue",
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
            variant="green",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# Konten Utama Berbasis 5 Tabs
# -----------------------------------------------------------------------------
tab_forecast, tab_eval, tab_diag, tab_data, tab_present = st.tabs(
    [
        "📈 Peramalan & Tren",
        "🎯 Evaluasi Model",
        "🔬 Diagnostik ARIMA",
        "📋 Data Historis",
        "🎤 Panduan Presentasi",
    ]
)

# TAB 1: Peramalan & Tren
with tab_forecast:
    with st.container(border=True):
        st.subheader(f"Proyeksi Kurs {n_forecast} Hari Kerja ke Depan")
        fig_forecast = build_forecast_chart(data[value_col], df_forecast, lookback_days)
        st.plotly_chart(fig_forecast, use_container_width=True)

        fc_min = float(df_forecast["Prediksi Kurs"].min())
        fc_max = float(df_forecast["Prediksi Kurs"].max())
        ci_low_last = float(df_forecast["Batas Bawah (95%)"].iloc[-1])
        ci_high_last = float(df_forecast["Batas Atas (95%)"].iloc[-1])
        trend_word = (
            "cenderung menguat (USD naik terhadap Rupiah)"
            if fc_diff >= 0
            else "cenderung melemah (USD turun terhadap Rupiah)"
        )
        st.markdown(
            f"""
            <div class="insight-box">
                <strong>Ringkasan Proyeksi:</strong> Selama <b>{n_forecast} hari kerja</b> ke depan,
                model <b>ARIMA{full_model.order}</b> memproyeksikan nilai tukar USD/IDR {trend_word}
                menuju <b>{format_idr(final_forecast)}</b> ({fc_pct:+.2f}% dibanding kurs terakhir),
                dengan rentang proyeksi titik antara <b>{format_idr(fc_min)}</b> hingga <b>{format_idr(fc_max)}</b>.<br>
                <strong>Makna Confidence Interval 95%:</strong> Pada hari ke-{n_forecast}, kurs diperkirakan berada
                di antara <b>{format_idr(ci_low_last)}</b> sampai <b>{format_idr(ci_high_last)}</b> dengan tingkat kepercayaan 95%
                (area pita melebar karena ketidakpastian makin tinggi di horizon yang lebih jauh).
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
        st.dataframe(df_display, use_container_width=True, hide_index=True)

# TAB 2: Evaluasi Model
with tab_eval:
    with st.container(border=True):
        st.subheader("Visualisasi Backtesting (Data Latih vs Data Uji)")
        st.caption(
            f"Pembagian data kronologis: **{len(train):,} hari** data latih ({train_size_pct}%) "
            f"dan **{len(test):,} hari** data uji ({100 - train_size_pct}%)."
        )
        fig_backtest = build_backtest_chart(train, test, test_pred)
        st.plotly_chart(fig_backtest, use_container_width=True)

    e1, e2, e3, e4 = st.columns(4)
    with e1:
        with st.container(border=True):
            st.metric("MAPE (Data Uji)", f"{mape:.2f}%")
    with e2:
        with st.container(border=True):
            st.metric("RMSE (Data Uji)", format_idr(rmse))
    with e3:
        with st.container(border=True):
            st.metric("MAE (Data Uji)", format_idr(mae))
    with e4:
        aic_eval = eval_model.aic() if hasattr(eval_model, "aic") else None
        with st.container(border=True):
            st.metric(
                "Ordo Model Uji",
                f"ARIMA{eval_model.order}",
                delta=f"AIC: {aic_eval:,.1f}" if aic_eval is not None else None,
                delta_color="off",
            )

    st.markdown(
        f"""
        <div class="explain-box">
            <strong>Cara Membaca Evaluasi Model Ini:</strong><br>
            • <b>MAPE ({mape:.2f}%):</b> Rata-rata persentase selisih antara prediksi dan data asli pada data uji.
              Karena nilainya berada di kategori <b>{mape_label}</b>, model ini layak untuk peramalan jangka pendek.<br>
            • <b>MAE ({format_idr(mae)}) &amp; RMSE ({format_idr(rmse)}):</b> Menunjukkan rata-rata besarnya kesalahan prediksi
              dalam satuan Rupiah (RMSE memberi bobot lebih besar pada error yang ekstrem).<br>
            • <b>Backtesting Out-of-Sample:</b> Model hanya dilatih pada {train_size_pct}% data awal, lalu diuji menebak
              {100 - train_size_pct}% data terakhir agar evaluasinya jujur dan tidak <i>overfitting</i>.
        </div>
        """,
        unsafe_allow_html=True,
    )

# TAB 3: Diagnostik ARIMA
with tab_diag:
    p_desc, d_desc, q_desc = describe_arima_order(full_model.order)

    with st.container(border=True):
        st.subheader(f"1. Interpretasi Parameter Model Terpilih: ARIMA{full_model.order}")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Ordo AR (p)", f"{p_ord}", help="Jumlah lag AutoRegressive")
        with m2:
            st.metric("Ordo Differencing (d)", f"{d_ord}", help="Jumlah pembedaan agar stasioner")
        with m3:
            st.metric("Ordo MA (q)", f"{q_ord}", help="Jumlah lag Moving Average")
        with m4:
            st.metric(
                "AIC / BIC",
                f"{full_aic:,.1f}" if full_aic is not None else "-",
                delta=f"BIC: {full_bic:,.1f}" if full_bic is not None else None,
                delta_color="off",
            )

        st.markdown(
            f"""
            <div class="explain-box">
                <strong>Arti Angka ({p_ord}, {d_ord}, {q_ord}) untuk Dijelaskan ke Dosen:</strong><br>
                • <b>p = {p_ord} (AutoRegressive):</b> {p_desc}<br>
                • <b>d = {d_ord} (Integrated / Differencing):</b> {d_desc}<br>
                • <b>q = {q_ord} (Moving Average):</b> {q_desc}<br>
                • <b>Pemilihan Otomatis:</b> Auto-ARIMA mencari kombinasi <i>(p, d, q)</i> dengan nilai <b>AIC</b> terkecil
                  untuk menyeimbangkan ketepatan model dan kesederhanaan parameter.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("2. Uji Stasioneritas (Augmented Dickey-Fuller / ADF Test)")
        st.caption(
            "Syarat utama ARIMA adalah data harus stasioner (p-value < 0,05). Jika data asli belum stasioner, "
            "dilakukan differencing sebanyak d kali."
        )
        adf_col1, adf_col2 = st.columns(2)
        with adf_col1:
            with st.container(border=True):
                st.markdown("**A. Data Asli (Level)**")
                if adf_level:
                    status_lvl = "Stasioner (p < 0,05)" if adf_level["is_stationary"] else "Tidak Stasioner (p ≥ 0,05)"
                    st.metric("ADF Statistic", f"{adf_level['stat']:.4f}", delta=status_lvl, delta_color="off")
                    st.write(f"- **p-value:** `{adf_level['pvalue']:.4f}`")
                    st.write(f"- **Nilai Kritis 5%:** `{adf_level['crit_5pct']:.4f}`")
                else:
                    st.info("Data belum mencukupi untuk uji ADF level.")

        with adf_col2:
            with st.container(border=True):
                st.markdown(f"**B. Data Setelah Differencing {diff_order_for_check}x (d={diff_order_for_check})**")
                if adf_diff:
                    status_diff = "Sudah Stasioner (p < 0,05)" if adf_diff["is_stationary"] else "Belum Stasioner"
                    st.metric("ADF Statistic", f"{adf_diff['stat']:.4f}", delta=status_diff, delta_color="off")
                    st.write(f"- **p-value:** `{adf_diff['pvalue']:.6f}`")
                    st.write(f"- **Nilai Kritis 5%:** `{adf_diff['crit_5pct']:.4f}`")
                else:
                    st.info("Data belum mencukupi untuk uji ADF differencing.")

    with st.container(border=True):
        st.subheader("3. Analisis Autokorelasi (Grafik ACF & PACF)")
        st.caption(
            "Batang yang melewati garis biru putus-putus (batas signifikansi 95%) menandakan adanya korelasi signifikan "
            "yang menjadi dasar penentuan ordo q (dari ACF) dan ordo p (dari PACF)."
        )
        c_acf, c_pacf = st.columns(2)
        with c_acf:
            st.plotly_chart(build_corr_chart(stationary_vals, is_pacf=False), use_container_width=True)
        with c_pacf:
            st.plotly_chart(build_corr_chart(stationary_vals, is_pacf=True), use_container_width=True)

    with st.container(border=True):
        st.subheader("4. Diagnostik Residual (Uji Kelayakan Model)")
        if len(resid_vals) > 0:
            r_line, r_hist = build_residual_charts(resid_dates, resid_vals)
            rc1, rc2 = st.columns(2)
            with rc1:
                st.plotly_chart(r_line, use_container_width=True)
            with rc2:
                st.plotly_chart(r_hist, use_container_width=True)

            lb_text = (
                f"p-value Uji Ljung-Box = <b>{lb_pvalue:.4f}</b> "
                + (
                    "(<b>> 0,05</b> → residual bersifat <i>white noise</i> / acak, artinya tidak ada pola informasi yang terlewat dan model layak dipakai)."
                    if lb_pvalue > 0.05
                    else "(<b>≤ 0,05</b> → masih terdapat sedikit autokorelasi sisaan karena volatilitas pasar valuta asing)."
                )
                if lb_pvalue is not None
                else "Uji Ljung-Box tidak tersedia untuk panjang data ini."
            )
            st.markdown(
                f"""
                <div class="insight-box">
                    <strong>Kesimpulan Diagnostik Residual:</strong><br>
                    • Rata-rata residual = <b>{format_idr(float(np.mean(resid_vals)))}</b> (ideal mendekati Rp 0, artinya prediksi tidak bias).<br>
                    • {lb_text}
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Residual model belum tersedia.")

# TAB 4: Data Historis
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
        st.subheader("Pratinjau Data Terbaru (50 Baris Terakhir)")
        preview_df = data[[value_col]].sort_index(ascending=False).reset_index()
        preview_df.columns = ["Tanggal", "Kurs (IDR)"]
        preview_df["Tanggal"] = preview_df["Tanggal"].dt.strftime("%d %b %Y")
        preview_df["Kurs (IDR)"] = preview_df["Kurs (IDR)"].apply(format_idr)
        st.dataframe(preview_df.head(50), use_container_width=True, hide_index=True)

# TAB 5: Panduan Presentasi ke Dosen
with tab_present:
    with st.container(border=True):
        st.subheader("🎤 Naskah Penjelasan Siap Baca (Otomatis Sesuai Data Aktif)")
        adf_lvl_p = f"{adf_level['pvalue']:.4f}" if adf_level else "-"
        adf_diff_p = f"{adf_diff['pvalue']:.6f}" if adf_diff else "-"
        st.markdown(
            f"""
            <div class="script-box">
                "Selamat pagi/siang Pak/Bu. Pada proyek Peramalan Bisnis ini, saya membangun sistem peramalan
                nilai tukar <b>USD terhadap Rupiah (JISDOR Bank Indonesia)</b> menggunakan metode
                <b>Time Series Auto-ARIMA</b>.<br><br>
                <b>1. Data:</b> Dataset yang digunakan berjumlah <b>{len(data):,} hari kerja</b> dari periode
                <b>{first_date.strftime('%d %b %Y')}</b> sampai <b>{last_date.strftime('%d %b %Y')}</b>, dengan kurs
                terakhir sebesar <b>{format_idr(last_actual)}</b>.<br>
                <b>2. Stasioneritas &amp; Model:</b> Pada uji ADF data asli diperoleh p-value <b>{adf_lvl_p}</b>, dan
                setelah differencing p-value menjadi <b>{adf_diff_p}</b> (&lt; 0,05, stasioner). Algoritma Auto-ARIMA
                memilih model terbaik <b>ARIMA{full_model.order}</b> berdasarkan nilai AIC terkecil.<br>
                <b>3. Evaluasi Akurasi:</b> Sebelum meramal ke depan, data dibagi <b>{train_size_pct}% data latih</b> dan
                <b>{100 - train_size_pct}% data uji</b>. Hasil backtesting menunjukkan <b>MAPE sebesar {mape:.2f}%</b>
                (kategori <b>{mape_label}</b>) dengan <b>RMSE {format_idr(rmse)}</b>.<br>
                <b>4. Hasil Peramalan:</b> Untuk <b>{n_forecast} hari kerja ke depan</b> hingga
                <b>{forecast_dates[-1].strftime('%d %b %Y')}</b>, kurs diproyeksikan berada di kisaran
                <b>{format_idr(final_forecast)}</b> ({fc_pct:+.2f}%) dengan rentang kepercayaan 95% antara
                <b>{format_idr(float(df_forecast['Batas Bawah (95%)'].iloc[-1]))}</b> hingga
                <b>{format_idr(float(df_forecast['Batas Atas (95%)'].iloc[-1]))}</b>."
            </div>
            """,
            unsafe_allow_html=True,
        )

    with st.container(border=True):
        st.subheader("❓ Pertanyaan Dosen yang Sering Muncul & Jawabannya")
        with st.expander("1. Kenapa memakai ARIMA, bukan Regresi Linear biasa?", expanded=True):
            st.write(
                "Karena nilai tukar mata uang adalah data deret waktu (time series) yang memiliki "
                "ketergantungan antar-waktu (autokorelasi) dan fluktuasi acak, bukan sekadar garis lurus terhadap waktu. "
                "ARIMA menangkap pola lag historis (AR), tren lewat differencing (I), dan kejutan error sebelumnya (MA)."
            )
        with st.expander("2. Kenapa garis proyeksinya terlihat relatif landai / stabil?", expanded=True):
            st.write(
                "Model ARIMA univariat hanya memproyeksikan pola historis kurs itu sendiri tanpa variabel makro eksternal "
                "(seperti suku bunga The Fed atau inflasi). Oleh karena itu, secara teori peramalan jangka pendek "
                "(1–10 hari kerja) nilainya cenderung konvergen halus di sekitar tren terakhir, sedangkan ketidakpastiannya "
                "tercermin dari pita Confidence Interval 95% yang melebar."
            )
        with st.expander("3. Apa kegunaan praktis hasil ini bagi bisnis?", expanded=True):
            st.write(
                "Perusahaan ekspor-impor atau manajemen keuangan dapat memakai titik prediksi dan batas atas/bawah 95% "
                "(yang bisa langsung diunduh ke Excel/CSV) sebagai acuan budgeting biaya impor, penetapan harga jual, "
                "serta keputusan lindung nilai (hedging) jangka pendek."
            )