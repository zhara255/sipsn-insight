from pathlib import Path
from io import BytesIO
import json
import html
import re

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import pydeck as pdk
import streamlit as st

# ============================================================
# 1. KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="SIPSN Insight | Kinerja Pengelolaan Sampah 2025",
    page_icon="♻️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "deployment_artifacts"

MODEL_PATH = ARTIFACT_DIR / "model_kmeans_sipsn_2025.joblib"
DATA_PATH = ARTIFACT_DIR / "hasil_cluster_kabupaten_kota.csv"
PROFILE_PATH = ARTIFACT_DIR / "profil_cluster.csv"
GEOJSON_PATH = ARTIFACT_DIR / "hasil_cluster_kabupaten_kota.geojson"

# Tema utama biru profesional.
BLUE = "#2563EB"
BLUE_DARK = "#1D4ED8"
BLUE_LIGHT = "#DBEAFE"
BLUE_PALE = "#EFF6FF"
TEXT = "#172033"
MUTED = "#64748B"
BORDER = "#E2E8F0"
NO_DATA_HEX = "#DCE2EA"
OTHER_CLUSTER_HEX = "#E8EDF5"

FEATURE_LABELS = {
    "persen_pengurangan": "Persentase Pengurangan",
    "persen_penanganan": "Persentase Penanganan",
    "persen_recycling_rate": "Recycling Rate",
    "persen_open_dumping": "Persentase Open Dumping",
}

# Warna cluster untuk tampilan aplikasi. Nomor cluster internal tetap 0-based.
CLUSTER_PALETTE = [
    "#3B82F6",  # biru
    "#14B8A6",  # teal
    "#F59E0B",  # amber
    "#8B5CF6",  # violet
    "#EC4899",  # pink
    "#06B6D4",  # cyan
    "#84CC16",  # lime
    "#64748B",  # slate
]

NAV_ITEMS = [
    "Dashboard",
    "Prediksi Cluster",
    "Cluster",
    "Data Wilayah",
    "Tentang Aplikasi",
]


# ============================================================
# 2. CSS
# ============================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif;
        color: {TEXT};
    }}
    .stApp {{ background: #F5F7FB; }}
    html, body, [class*="css"], [data-testid="stMarkdownContainer"] {{
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
        letter-spacing: -0.01em;
    }}
    p, label, input, button, textarea, th, td {{
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
    }}
    h1, h2, h3, h4 {{
        font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
        letter-spacing: -0.035em;
    }}
    [data-testid="stHeader"] {{ background: rgba(245,247,251,.96); }}
    [data-testid="stSidebar"] {{
        background: #FFFFFF;
        border-right: 1px solid {BORDER};
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding: .25rem .85rem .8rem .85rem !important;
    }}
    /* Kurangi ruang kosong bawaan Streamlit di atas isi sidebar. */
    section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
        min-height: 2.35rem !important;
        height: 2.35rem !important;
        padding: .15rem .45rem 0 .45rem !important;
        margin: 0 !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
        padding-top: 0 !important;
        margin-top: 0 !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {{
        padding-top: .15rem !important;
        margin-top: 0 !important;
    }}
    .brand {{
        color: {BLUE_DARK};
        font-size: 1.38rem;
        font-weight: 800;
        letter-spacing: -.65px;
        padding: .12rem .45rem .05rem;
        line-height: 1.2;
        margin-top: 0 !important;
    }}
    .brand-sub {{
        color: {MUTED};
        font-size: .61rem;
        letter-spacing: .55px;
        font-weight: 700;
        white-space: nowrap;
        line-height: 1.35;
        padding: 0 .48rem .9rem;
    }}
    .nav-heading {{
        color: #94A3B8;
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: 1px;
        padding: .08rem .45rem .5rem;
        margin-top: 0 !important;
    }}

    /* Sidebar: lima tombol seragam, tanpa radio/bulatan. */
    section[data-testid="stSidebar"] div[data-testid="stButton"] {{
        width: 100%;
        margin: 0 0 .52rem 0;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button {{
        width: 100%;
        min-height: 49px;
        height: 49px;
        justify-content: flex-start;
        text-align: left;
        padding: 0 1rem;
        border-radius: 9px;
        border: 1px solid {BORDER};
        background: #F8FAFC;
        color: #334155;
        font-size: .94rem;
        font-weight: 600;
        box-shadow: none;
        transition: all .15s ease-in-out;
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button:hover {{
        background: {BLUE_PALE};
        border-color: #93C5FD;
        color: {BLUE_DARK};
    }}
    section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {{
        background: {BLUE};
        border-color: {BLUE};
        color: #FFFFFF;
        box-shadow: 0 4px 10px rgba(37,99,235,.16);
    }}
    .stCaption, [data-testid="stCaptionContainer"] {{
        color: {MUTED};
        font-size: .78rem;
    }}
    [data-testid="stMetricValue"] {{
        font-family: 'Plus Jakarta Sans', sans-serif !important;
        font-weight: 800 !important;
    }}
    .sidebar-foot {{
        color: {MUTED};
        font-size: .72rem;
        line-height: 1.55;
        padding: .55rem .45rem;
    }}
    section[data-testid="stSidebar"] hr {{
        margin: .55rem 0 .45rem 0;
    }}

    .page-kicker {{
        color: {BLUE};
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: 1.2px;
        margin-bottom: .3rem;
    }}
    .page-title {{
        color: {TEXT};
        font-size: 1.85rem;
        line-height: 1.2;
        font-weight: 800;
        margin: 0 0 .35rem;
    }}
    .page-subtitle {{
        color: {MUTED};
        font-size: .91rem;
        margin-bottom: 1.15rem;
    }}
    .dashboard-hero {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(118deg, #FFFFFF 0%, #EFF6FF 58%, #E3EEFF 100%);
        border: 1px solid #D5E3F7;
        border-radius: 19px;
        padding: 24px 27px 22px;
        margin: 0 0 15px 0;
        box-shadow: 0 8px 24px rgba(37, 99, 235, .065);
    }}
    .dashboard-hero:after {{
        content: "";
        position: absolute;
        right: -48px;
        top: -82px;
        width: 225px;
        height: 225px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(96,165,250,.22) 0%, rgba(96,165,250,0) 70%);
        pointer-events: none;
    }}
    .hero-topline {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 14px;
        position: relative;
        z-index: 1;
        margin-bottom: 12px;
    }}
    .hero-kicker {{
        display: inline-flex;
        align-items: center;
        gap: 7px;
        color: #2457A7;
        background: rgba(219,234,254,.78);
        border: 1px solid #C8DCF9;
        border-radius: 999px;
        padding: 6px 11px;
        font-size: .69rem;
        font-weight: 800;
        letter-spacing: .85px;
    }}
    .hero-period {{
        color: #516782;
        font-size: .74rem;
        font-weight: 700;
        background: rgba(255,255,255,.76);
        border: 1px solid #D8E5F5;
        border-radius: 999px;
        padding: 6px 11px;
        white-space: nowrap;
    }}
    .hero-title {{
        position: relative;
        z-index: 1;
        color: #14233D;
        font-size: clamp(1.55rem, 2.3vw, 2.1rem);
        line-height: 1.18;
        letter-spacing: -.055em;
        font-weight: 800;
        margin: 0 0 8px 0;
    }}
    .hero-description {{
        position: relative;
        z-index: 1;
        color: #62728A;
        font-size: .89rem;
        line-height: 1.6;
        max-width: 760px;
        margin: 0;
    }}
    .dashboard-filter-label {{
        color: #64748B;
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .75px;
        text-transform: uppercase;
        margin: 0 0 2px 0;
    }}
    .section-title {{
        color: {TEXT};
        font-size: 1.02rem;
        font-weight: 800;
        margin-bottom: .25rem;
    }}
    .section-caption {{
        color: {MUTED};
        font-size: .78rem;
        margin-bottom: .75rem;
    }}
    .metric-card {{
        border: 1px solid transparent;
        border-radius: 15px;
        padding: 17px 18px;
        min-height: 116px;
        box-shadow: 0 7px 20px rgba(15,23,42,.055);
        transition: transform .16s ease, box-shadow .16s ease;
    }}
    .metric-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 24px rgba(15,23,42,.09);
    }}
    .metric-blue {{ background: linear-gradient(135deg,#EAF2FF 0%,#DCEBFF 100%); border-color:#C7DCFF; }}
    .metric-teal {{ background: linear-gradient(135deg,#E4FAF5 0%,#CFF5EA 100%); border-color:#B9EBDD; }}
    .metric-violet {{ background: linear-gradient(135deg,#F1ECFF 0%,#E6DEFF 100%); border-color:#D9CEFF; }}
    .metric-amber {{ background: linear-gradient(135deg,#FFF6E3 0%,#FDECC7 100%); border-color:#F8DFA7; }}
    .metric-label {{ color: #42516A; font-size: .79rem; font-weight: 700; }}
    .metric-value {{
        color: #172033;
        font-size: 1.58rem;
        font-weight: 800;
        margin-top: .43rem;
        line-height: 1.18;
        letter-spacing: -0.04em;
    }}
    .metric-note {{ color: #52627A; font-size: .73rem; margin-top: .35rem; }}
    .panel {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-radius: 14px;
        padding: 16px 18px;
        box-shadow: 0 3px 12px rgba(15,23,42,.03);
    }}

    .detail-name {{ color: {TEXT}; font-size: 1.1rem; font-weight: 800; }}
    .detail-sub {{ color: {MUTED}; font-size: .8rem; margin: .15rem 0 .6rem; }}
    .cluster-chip {{
        display: inline-block;
        color: {BLUE_DARK};
        background: {BLUE_LIGHT};
        border: 1px solid #BFDBFE;
        padding: 5px 10px;
        border-radius: 7px;
        font-size: .76rem;
        font-weight: 800;
    }}
    .detail-row {{
        display: flex;
        justify-content: space-between;
        gap: 12px;
        padding: 9px 0;
        border-bottom: 1px solid #EDF2F7;
        font-size: .81rem;
    }}
    .detail-row:last-child {{ border-bottom: none; }}
    .detail-label {{ color: {MUTED}; }}
    .detail-value {{ color: {TEXT}; font-weight: 700; text-align: right; }}
    .info-box {{
        background: {BLUE_PALE};
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 11px 13px;
        color: #1E40AF;
        font-size: .8rem;
    }}
    .recommendation {{
        background: #FFFFFF;
        border: 1px solid {BORDER};
        border-left: 4px solid {BLUE};
        border-radius: 9px;
        padding: 11px 13px;
        margin: .45rem 0;
        color: #334155;
        font-size: .84rem;
    }}
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div {{
        border-radius: 8px;
        border-color: {BORDER};
    }}
    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button,
    div[data-testid="stFormSubmitButton"] button {{
        border-radius: 8px;
        font-weight: 700;
    }}
    div[data-testid="stDataFrame"] {{
        border: 1px solid {BORDER};
        border-radius: 9px;
        overflow: hidden;
    }}
    .about-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 10px;
        box-shadow: 0 4px 12px rgba(232,93,130,.10);
    }}
    .about-card .about-title {{
        color: #5A1730;
        font-weight: 800;
        font-size: .92rem;
    }}
    .about-content {{
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 10px;
        padding: 12px 14px;
        margin-top: 8px;
        color: #374151;
        line-height: 1.6;
    }}
    .characteristic-card {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }}
    .characteristic-card .metric-line {{
        border-bottom: 1px solid rgba(90,23,48,.16);
    }}
    .prediction-highlight {{
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 14px;
        padding: 16px 18px;
    }}
    footer {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. FUNGSI BANTU
# ============================================================
@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_data
def load_dataset(path: str):
    return pd.read_csv(path)


@st.cache_data
def load_profile(path: str):
    profile_df = pd.read_csv(path, index_col=0)
    profile_df.index = pd.to_numeric(profile_df.index, errors="coerce")
    profile_df = profile_df.loc[profile_df.index.notna()].copy()
    profile_df.index = profile_df.index.astype(int)
    return profile_df


@st.cache_data
def load_geojson(path: str):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def fmt_number(value, decimals=2):
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(number):
        return "Tidak tersedia"
    return f"{number:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def fmt_ton(value, decimals=2):
    if pd.isna(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]):
        return "Tidak tersedia"
    return f"{fmt_number(value, decimals)} ton/tahun"


def cluster_name(cluster_id):
    return f"Cluster {int(cluster_id) + 1}"


def hex_to_rgba(color_hex, alpha=220):
    color_hex = str(color_hex).strip().lstrip("#")
    if len(color_hex) != 6:
        return [37, 99, 235, alpha]
    try:
        return [int(color_hex[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]
    except ValueError:
        return [37, 99, 235, alpha]


def get_cluster_colors(cluster_ids, model_bundle):
    # Warna hanya mengatur tampilan aplikasi; tidak mengubah label atau model K-Means.
    color_map = {}
    for index, cid in enumerate(sorted(cluster_ids)):
        color_map[int(cid)] = CLUSTER_PALETTE[index % len(CLUSTER_PALETTE)]
    return color_map


def show_metric(label, value, note="", tone="blue"):
    allowed_tones = {"blue", "teal", "violet", "amber"}
    tone = tone if tone in allowed_tones else "blue"
    st.markdown(
        f"""
        <div class="metric-card metric-{tone}">
            <div class="metric-label">{html.escape(str(label))}</div>
            <div class="metric-value">{html.escape(str(value))}</div>
            <div class="metric-note">{html.escape(str(note))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_region_detail(row, features):
    cid = int(row["cluster"])
    st.markdown(
        f'<div class="detail-name">{html.escape(str(row["nama_kabkota"]))}</div>'
        f'<div class="detail-sub">{html.escape(str(row["nama_provinsi"]))}</div>'
        f'<span class="cluster-chip">{cluster_name(cid)}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="detail-row"><span class="detail-label">Timbulan sampah tahunan</span>'
        f'<span class="detail-value">{fmt_ton(row.get("jml_timbulan_tahun"))}</span></div>',
        unsafe_allow_html=True,
    )
    for feature in features:
        label = FEATURE_LABELS.get(feature, feature)
        st.markdown(
            f'<div class="detail-row"><span class="detail-label">{html.escape(label)}</span>'
            f'<span class="detail-value">{fmt_number(row.get(feature))}%</span></div>',
            unsafe_allow_html=True,
        )


def make_recommendations(input_values, training_data, feature_columns):
    """Memberikan saran tindak lanjut awal berdasarkan posisi input terhadap median dataset."""
    medians = training_data[feature_columns].median(numeric_only=True)
    suggestions = []

    detailed_actions = {
        "persen_pengurangan": (
            "Fokus pada pengurangan dari sumber melalui pemilahan sejak rumah tangga dan kawasan usaha, "
            "program 3R, pembatasan penggunaan produk sekali pakai, penggunaan kembali material, penguatan "
            "bank sampah, serta edukasi dan insentif bagi masyarakat maupun pelaku usaha. Capaian dapat "
            "dipantau melalui volume sampah yang berhasil dicegah atau dikurangi dibandingkan timbulan."
        ),
        "persen_penanganan": (
            "Prioritaskan perluasan cakupan pengumpulan dan pengangkutan, evaluasi rute serta frekuensi layanan, "
            "kecukupan armada dan tenaga operasional, peningkatan kapasitas fasilitas pengolahan, serta pencatatan "
            "volume sampah pada setiap tahap layanan. Perbaikan diarahkan agar sampah yang sudah terkumpul "
            "benar-benar masuk ke proses penanganan yang tercatat."
        ),
        "persen_recycling_rate": (
            "Perkuat pemilahan material yang masih bernilai, kapasitas fasilitas daur ulang, bank sampah dan "
            "pusat pengolahan, serta kemitraan dengan pelaku daur ulang. Kualitas pemilahan perlu diperbaiki "
            "agar material yang dapat dipulihkan tidak tercampur dan berakhir di TPA."
        ),
        "persen_open_dumping": (
            "Prioritaskan pengurangan pembuangan terbuka dengan mengalihkan sampah ke fasilitas pemrosesan akhir "
            "yang sesuai, memperkuat pengawasan dan pencatatan operasional TPA, mengendalikan atau menutup area "
            "open dumping secara bertahap, serta meningkatkan pengurangan dan pengolahan di hulu untuk menekan "
            "beban sampah menuju TPA."
        ),
    }

    for feature in feature_columns:
        value = float(input_values[feature])
        median_value = float(medians[feature])
        label = FEATURE_LABELS.get(feature, feature)
        gap = value - median_value

        if feature == "persen_open_dumping":
            if value > median_value:
                priority = "Prioritas tinggi"
                detail = detailed_actions[feature] + f" Nilai input {value:.2f}% berada {abs(gap):.2f} poin di atas median dataset ({median_value:.2f}%), sehingga indikator ini menjadi perhatian utama."
            else:
                priority = "Pertahankan"
                detail = "" + detailed_actions[feature].replace("Prioritaskan", "Pertahankan") + f" Nilai input {value:.2f}% berada pada atau di bawah median dataset ({median_value:.2f}%)."
        elif value < median_value:
            priority = "Perlu ditingkatkan"
            detail = detailed_actions[feature] + f" Nilai input {value:.2f}% berada {abs(gap):.2f} poin di bawah median dataset ({median_value:.2f}%)."
        else:
            priority = "Pertahankan"
            detail = "Pertahankan capaian saat ini melalui pemantauan berkala, pencatatan data yang konsisten, dan evaluasi layanan secara rutin." + f" Nilai input {value:.2f}% berada pada atau di atas median dataset ({median_value:.2f}%)."

        suggestions.append({
            "label": label,
            "value": value,
            "median": median_value,
            "priority": priority,
            "detail": detail,
        })

    return suggestions

def cluster_characteristic_text(cluster_id, profile_df):
    """Membuat ringkasan karakteristik cluster berdasarkan profil rata-rata."""
    if cluster_id not in profile_df.index:
        return "Profil cluster belum tersedia."

    row = profile_df.loc[cluster_id]
    sentences = []

    positive_features = [
        "persen_pengurangan",
        "persen_penanganan",
        "persen_recycling_rate",
    ]
    positive_labels = {
        "persen_pengurangan": "pengurangan",
        "persen_penanganan": "penanganan",
        "persen_recycling_rate": "recycling rate",
    }

    for feature in positive_features:
        if feature not in profile_df.columns:
            continue
        series = pd.to_numeric(profile_df[feature], errors="coerce")
        value = pd.to_numeric(pd.Series([row.get(feature)]), errors="coerce").iloc[0]
        if pd.isna(value):
            continue
        max_value = series.max()
        min_value = series.min()
        median_value = series.median()
        label = positive_labels[feature]
        if value == max_value:
            level = "tertinggi"
        elif value == min_value:
            level = "terendah"
        elif value >= median_value:
            level = "relatif tinggi"
        else:
            level = "relatif rendah"
        sentences.append(f"{label} {level} ({fmt_number(value)}%)")

    if "persen_open_dumping" in profile_df.columns:
        series = pd.to_numeric(profile_df["persen_open_dumping"], errors="coerce")
        value = pd.to_numeric(pd.Series([row.get("persen_open_dumping")]), errors="coerce").iloc[0]
        if not pd.isna(value):
            max_value = series.max()
            min_value = series.min()
            median_value = series.median()
            if value == max_value:
                level = "tertinggi"
            elif value == min_value:
                level = "terendah"
            elif value <= median_value:
                level = "relatif rendah"
            else:
                level = "relatif tinggi"
            sentences.append(f"open dumping {level} ({fmt_number(value)}%)")

    return "; ".join(sentences) + "."


def get_prediction_analysis(input_values, bundle, profile_df, features):
    """Menganalisis hasil prediksi berdasarkan jarak input ke centroid K-Means."""
    input_frame = pd.DataFrame(
        [[input_values[feature] for feature in features]],
        columns=features,
    )
    transformed = bundle["quantile_transformer"].transform(input_frame)
    scaled = bundle["minmax_scaler"].transform(transformed)
    model = bundle["kmeans_model"]

    distances = np.linalg.norm(model.cluster_centers_ - scaled[0], axis=1)
    predicted_cluster = int(np.argmin(distances))
    contributions = np.abs(model.cluster_centers_[predicted_cluster] - scaled[0])
    ordered_features = np.argsort(contributions)

    close_features = []
    for idx in ordered_features[:min(3, len(features))]:
        feature = features[int(idx)]
        close_features.append({
            "feature": feature,
            "label": FEATURE_LABELS.get(feature, feature),
            "contribution": float(contributions[int(idx)]),
            "input": float(input_values[feature]),
            "cluster_mean": float(profile_df.loc[predicted_cluster, feature])
            if predicted_cluster in profile_df.index and feature in profile_df.columns
            else np.nan,
        })

    return {
        "predicted_cluster": predicted_cluster,
        "distances": distances,
        "selected_distance": float(distances[predicted_cluster]),
        "closest_features": close_features,
        "scaled_input": scaled[0],
    }


def build_interactive_geojson(source_geojson, data_frame, cluster_color_map):
    """Menambahkan data kabupaten/kota ke properti GeoJSON dengan kunci region_key."""
    data_lookup = (
        data_frame.assign(region_key=data_frame["region_key"].astype(str))
        .set_index("region_key")
        .to_dict("index")
    )

    result = {"type": "FeatureCollection", "features": []}

    for source_feature in source_geojson.get("features", []):
        feature = dict(source_feature)
        properties = dict(source_feature.get("properties", {}))
        region_key = str(properties.get("region_key", ""))
        row = data_lookup.get(region_key)

        if row is not None:
            cid = int(row["cluster"])
            properties["nama_kabkota"] = str(row["nama_kabkota"])
            properties["nama_provinsi"] = str(row["nama_provinsi"])
            properties["cluster"] = cid
            properties["cluster_label"] = cluster_name(cid)
            properties["jml_timbulan_tahun"] = (
                float(row["jml_timbulan_tahun"])
                if pd.notna(row["jml_timbulan_tahun"]) else None
            )
            properties["fill_color"] = hex_to_rgba(cluster_color_map[cid])
        else:
            properties["nama_kabkota"] = (
                properties.get("name") or properties.get("nama_kabkota") or region_key
            )
            properties["nama_provinsi"] = properties.get("nama_provinsi") or "Tidak tersedia"
            properties["cluster"] = None
            properties["cluster_label"] = "Tidak tersedia pada data SIPSN"
            properties["jml_timbulan_tahun"] = None
            properties["fill_color"] = hex_to_rgba(NO_DATA_HEX, 210)

        feature["properties"] = properties
        result["features"].append(feature)

    return result


def make_geojson_layer(feature_collection, muted_cluster_ids=None):
    muted_cluster_ids = set(muted_cluster_ids or [])
    adjusted_features = []

    for feature in feature_collection.get("features", []):
        f = dict(feature)
        props = dict(feature.get("properties", {}))
        cid = props.get("cluster")

        if cid is not None and int(cid) in muted_cluster_ids:
            props["fill_color"] = hex_to_rgba(OTHER_CLUSTER_HEX, 150)

        f["properties"] = props
        adjusted_features.append(f)

    adjusted_geojson = {
        "type": "FeatureCollection",
        "features": adjusted_features,
    }

    layer = pdk.Layer(
        "GeoJsonLayer",
        data=adjusted_geojson,
        id="kabupaten-kota-layer",
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="properties.fill_color",
        get_line_color=[255, 255, 255, 190],
        line_width_min_pixels=0.5,
        get_line_width=1,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 120],
    )
    return layer, adjusted_geojson


def extract_selected_region_key(event_state):
    """Mengambil region_key dari objek GeoJSON yang dipilih pada peta."""
    if event_state is None:
        return None

    try:
        selection = event_state.selection
    except Exception:
        selection = event_state.get("selection", {}) if isinstance(event_state, dict) else {}

    if not selection:
        return None

    objects = selection.get("objects", {})
    selected_objects = objects.get("kabupaten-kota-layer", [])

    if not selected_objects:
        return None

    selected_object = selected_objects[0]
    properties = selected_object.get("properties", selected_object)
    key = properties.get("region_key")
    return str(key) if key is not None else None


def local_province_slug(value):
    return re.sub(r"[^a-z0-9]+", "-", str(value).lower()).strip("-") or "all"


# ============================================================
# 4. SIDEBAR - LIMA MENU UTAMA, TOMBOL SERAGAM
# ============================================================
if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"

with st.sidebar:
    st.markdown('<div class="brand">SIPSN Insight</div>', unsafe_allow_html=True)
    st.markdown('<div class="brand-sub">DATA PENGELOLAAN SAMPAH · 2025</div>', unsafe_allow_html=True)
    st.markdown('<div class="nav-heading">MENU UTAMA</div>', unsafe_allow_html=True)

    for item in NAV_ITEMS:
        if st.button(
            item,
            key=f"nav_{item}",
            type="primary" if st.session_state.active_page == item else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_page = item
            st.rerun()

selected_page = st.session_state.active_page


# ============================================================
# 5. MEMUAT ARTEFAK DAN VALIDASI STRUKTUR
# ============================================================
st.markdown('<div class="page-kicker">SIPSN INSIGHT · CAPSTONE PROJECT</div>', unsafe_allow_html=True)

required_files = [MODEL_PATH, DATA_PATH, PROFILE_PATH, GEOJSON_PATH]
missing_files = [path.name for path in required_files if not path.exists()]

if missing_files:
    st.markdown('<div class="page-title">Aplikasi Segmentasi Pengelolaan Sampah</div>', unsafe_allow_html=True)
    st.error("Aplikasi belum dapat dijalankan karena artefak hasil notebook belum lengkap.")
    st.write("File yang belum ditemukan:")
    for filename in missing_files:
        st.write(f"- `{filename}`")
    st.info(
        "Jalankan notebook dari awal sampai akhir. Letakkan file model, CSV hasil "
        "clustering, CSV profil cluster, dan GeoJSON di folder `deployment_artifacts`."
    )
    st.stop()

bundle = load_model(str(MODEL_PATH))
df = load_dataset(str(DATA_PATH))
profile = load_profile(str(PROFILE_PATH))
geojson_source = load_geojson(str(GEOJSON_PATH))

required_bundle = [
    "quantile_transformer",
    "minmax_scaler",
    "kmeans_model",
    "feature_columns",
]
missing_bundle = [key for key in required_bundle if key not in bundle]
if missing_bundle:
    st.error("Model bundle tidak lengkap: " + ", ".join(missing_bundle))
    st.stop()

features = list(bundle["feature_columns"])
required_columns = [
    "region_key",
    "nama_provinsi",
    "nama_kabkota",
    "jml_timbulan_tahun",
    "cluster",
    *features,
]
missing_columns = [column for column in required_columns if column not in df.columns]
if missing_columns:
    st.error(
        "Kolom berikut belum ada pada `hasil_cluster_kabupaten_kota.csv`: "
        + ", ".join(missing_columns)
    )
    st.stop()

df["cluster"] = pd.to_numeric(df["cluster"], errors="coerce")
df["jml_timbulan_tahun"] = pd.to_numeric(df["jml_timbulan_tahun"], errors="coerce")
df = df.dropna(subset=["cluster"]).copy()
df["cluster"] = df["cluster"].astype(int)

cluster_ids = sorted(df["cluster"].unique())
cluster_colors = get_cluster_colors(cluster_ids, bundle)
cluster_name_map = {cid: cluster_name(cid) for cid in cluster_ids}

# Periksa bahwa profil cluster memuat setiap cluster.
missing_profiles = [cid for cid in cluster_ids if cid not in profile.index]
if missing_profiles:
    st.warning(
        "Profil untuk cluster berikut tidak ditemukan pada profil_cluster.csv: "
        + ", ".join(cluster_name(cid) for cid in missing_profiles)
    )

# GeoJSON dihubungkan dengan CSV menggunakan region_key.
map_geojson = build_interactive_geojson(geojson_source, df, cluster_colors)

# Ringkasan data aktual.
total_regions = len(df)
total_clusters = len(cluster_ids)
total_generation = df["jml_timbulan_tahun"].sum(min_count=1)
average_generation = df["jml_timbulan_tahun"].mean()
top_region = (
    df.dropna(subset=["jml_timbulan_tahun"])
    .sort_values("jml_timbulan_tahun", ascending=False)
    .head(1)
)
no_data_polygons = sum(
    1 for feat in map_geojson["features"]
    if feat.get("properties", {}).get("cluster") is None
)


# ============================================================
# 6. DASHBOARD
# ============================================================
if selected_page == "Dashboard":
    st.markdown(
        """
        <div class="dashboard-hero">
            <div class="hero-topline">
                <span class="hero-kicker">✦ SIPSN INSIGHT · ANALYTICS</span>
                <span class="hero-period">DATA 2025 &nbsp;|&nbsp; PERIODE II</span>
            </div>
            <div class="hero-title">Dashboard Kinerja Pengelolaan Sampah</div>
            <p class="hero-description">
                Pantau gambaran timbulan, capaian pengelolaan, dan persebaran hasil
                segmentasi kabupaten/kota di Indonesia melalui satu tampilan interaktif.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.markdown('<div class="dashboard-filter-label">PILIH CAKUPAN ANALISIS</div>', unsafe_allow_html=True)
        province_options_dashboard = ["Seluruh Indonesia"] + sorted(
            df["nama_provinsi"].dropna().astype(str).unique().tolist()
        )
        dashboard_province = st.selectbox(
            "Pilih cakupan wilayah",
            province_options_dashboard,
            key="dashboard_summary_province",
            label_visibility="collapsed",
        )

    dashboard_df = df.copy()
    if dashboard_province != "Seluruh Indonesia":
        dashboard_df = dashboard_df[
            dashboard_df["nama_provinsi"].astype(str) == dashboard_province
        ].copy()

    dashboard_df["jml_timbulan_tahun"] = pd.to_numeric(
        dashboard_df["jml_timbulan_tahun"], errors="coerce"
    )
    if "jml_kelola" in dashboard_df.columns:
        dashboard_df["jml_kelola"] = pd.to_numeric(
            dashboard_df["jml_kelola"], errors="coerce"
        )
    else:
        dashboard_df["jml_kelola"] = np.nan

    valid_generation = dashboard_df.dropna(subset=["jml_timbulan_tahun"]).copy()
    managed_valid = dashboard_df.dropna(subset=["jml_kelola"]).copy()

    highest_region = (
        valid_generation.nlargest(1, "jml_timbulan_tahun")
        if not valid_generation.empty else pd.DataFrame()
    )
    lowest_region = (
        valid_generation.nsmallest(1, "jml_timbulan_tahun")
        if not valid_generation.empty else pd.DataFrame()
    )

    total_generation_dashboard = valid_generation["jml_timbulan_tahun"].sum(min_count=1)
    total_managed = managed_valid["jml_kelola"].sum(min_count=1)

    metric_cols = st.columns(4, gap="medium")
    metric_specs = [
        (
            "Total Timbulan Sampah",
            f"{fmt_number(total_generation_dashboard, 0)} ton",
            "Akumulasi timbulan tahunan",
            "blue",
        ),
        (
            "Total Sampah Terkelola",
            f"{fmt_number(total_managed, 0)} ton" if pd.notna(total_managed) else "Tidak tersedia",
            "Berdasarkan data SIPSN",
            "teal",
        ),
        (
            "Wilayah Dianalisis",
            f"{len(dashboard_df):,}",
            "Kabupaten/kota pada filter aktif",
            "violet",
        ),
        (
            "Jumlah Cluster",
            f"{total_clusters}",
            "Hasil model K-Means",
            "amber",
        ),
    ]
    for col, spec in zip(metric_cols, metric_specs):
        with col:
            show_metric(*spec)

    # ------------------------------------------------------------
    # 1. RINGKASAN TIMBULAN
    # ------------------------------------------------------------
    st.write("")
    st.markdown('<div class="section-title">Ringkasan Timbulan Sampah per Wilayah</div>', unsafe_allow_html=True)
    extreme_cols = st.columns(2, gap="medium")

    with extreme_cols[0]:
        if not highest_region.empty:
            row = highest_region.iloc[0]
            cid = int(row["cluster"])
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg,#EAF2FF 0%,#D7E8FF 100%);
                    border:1px solid #C7DCFF;border-radius:15px;padding:19px 21px;
                    min-height:150px;box-shadow:0 6px 18px rgba(37,99,235,.07);">
                    <div style="font-size:.78rem;font-weight:700;color:#315A9C;margin-bottom:9px;">
                        ▲ WILAYAH DENGAN TIMBULAN TERBANYAK
                    </div>
                    <div style="font-size:1.15rem;font-weight:800;color:#172033;">
                        {html.escape(str(row["nama_kabkota"]))}
                    </div>
                    <div style="font-size:.79rem;color:#53657F;margin-top:2px;">
                        {html.escape(str(row["nama_provinsi"]))}
                    </div>
                    <div style="font-size:1.55rem;font-weight:800;color:#1D4ED8;margin-top:9px;">
                        {fmt_ton(row["jml_timbulan_tahun"])}
                    </div>
                    <span style="display:inline-block;margin-top:6px;padding:4px 9px;border-radius:7px;
                        background:#FFFFFFB8;color:#1D4ED8;font-size:.72rem;font-weight:800;">
                        {cluster_name(cid)}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Data timbulan tahunan tidak tersedia pada cakupan yang dipilih.")

    with extreme_cols[1]:
        if not lowest_region.empty:
            row = lowest_region.iloc[0]
            cid = int(row["cluster"])
            st.markdown(
                f"""
                <div style="background:linear-gradient(135deg,#E6FAF4 0%,#D2F4E8 100%);
                    border:1px solid #BCEAD9;border-radius:15px;padding:19px 21px;
                    min-height:150px;box-shadow:0 6px 18px rgba(15,118,110,.06);">
                    <div style="font-size:.78rem;font-weight:700;color:#147A67;margin-bottom:9px;">
                        ▼ WILAYAH DENGAN TIMBULAN PALING SEDIKIT
                    </div>
                    <div style="font-size:1.15rem;font-weight:800;color:#172033;">
                        {html.escape(str(row["nama_kabkota"]))}
                    </div>
                    <div style="font-size:.79rem;color:#53657F;margin-top:2px;">
                        {html.escape(str(row["nama_provinsi"]))}
                    </div>
                    <div style="font-size:1.55rem;font-weight:800;color:#0F766E;margin-top:9px;">
                        {fmt_ton(row["jml_timbulan_tahun"])}
                    </div>
                    <span style="display:inline-block;margin-top:6px;padding:4px 9px;border-radius:7px;
                        background:#FFFFFFB8;color:#0F766E;font-size:.72rem;font-weight:800;">
                        {cluster_name(cid)}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Data timbulan tahunan tidak tersedia pada cakupan yang dipilih.")

    # ------------------------------------------------------------
    # 2. VISUALISASI KINERJA
    # ------------------------------------------------------------
    st.write("")
    st.markdown('<div class="section-title">Visualisasi Kinerja Pengelolaan Sampah</div>', unsafe_allow_html=True)
    st.caption("Data pada grafik diurutkan berdasarkan nilai terbesar sehingga wilayah dengan nilai tertinggi tampil sebagai prioritas visual.")
    chart_col_1, chart_col_2 = st.columns(2, gap="medium")

    with chart_col_1:
        with st.container(border=True):
            st.markdown('<div class="section-title">Jumlah Sampah Terkelola</div>', unsafe_allow_html=True)
            st.caption("15 wilayah dengan jumlah sampah terkelola terbesar.")
            managed_data = dashboard_df.dropna(subset=["jml_kelola"]).copy()
            if not managed_data.empty:
                managed_data["jml_kelola"] = pd.to_numeric(managed_data["jml_kelola"], errors="coerce")
                managed_data = managed_data.dropna(subset=["jml_kelola"]).nlargest(15, "jml_kelola").copy()
                managed_data["Wilayah"] = managed_data["nama_kabkota"].astype(str)
                managed_data["Cluster"] = managed_data["cluster"].map(cluster_name_map)
                fig_managed = px.bar(
                    managed_data,
                    x="jml_kelola",
                    y="Wilayah",
                    orientation="h",
                    color="Cluster",
                    color_discrete_map={
                        cluster_name_map[cid]: cluster_colors[cid] for cid in cluster_ids
                    },
                    hover_data={
                        "nama_provinsi": True,
                        "jml_kelola": ":,.2f",
                        "Cluster": True,
                    },
                    labels={
                        "jml_kelola": "Sampah terkelola (ton)",
                        "Wilayah": "Kabupaten/Kota",
                        "Cluster": "Cluster",
                    },
                    category_orders={"Wilayah": managed_data["Wilayah"].tolist()},
                )
                fig_managed.update_layout(
                    height=430,
                    margin=dict(l=5, r=8, t=10, b=5),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT),
                    xaxis_title="Jumlah sampah terkelola (ton)",
                    yaxis_title="",
                    legend_title="Cluster",
                )
                fig_managed.update_yaxes(autorange="reversed")
                fig_managed.update_traces(marker_line_width=0)
                st.plotly_chart(fig_managed, use_container_width=True, config={"displayModeBar": False})
            else:
                st.warning("Kolom `jml_kelola` tidak tersedia atau tidak memiliki nilai numerik.")

    with chart_col_2:
        with st.container(border=True):
            st.markdown('<div class="section-title">Timbulan Sampah Tahunan per Wilayah</div>', unsafe_allow_html=True)
            st.caption("15 wilayah dengan timbulan tahunan terbesar.")
            generation_data = valid_generation.nlargest(15, "jml_timbulan_tahun").copy()
            generation_data["Wilayah"] = generation_data["nama_kabkota"].astype(str)
            generation_data["Cluster"] = generation_data["cluster"].map(cluster_name_map)

            if not generation_data.empty:
                fig_generation = px.bar(
                    generation_data,
                    x="jml_timbulan_tahun",
                    y="Wilayah",
                    orientation="h",
                    color="Cluster",
                    color_discrete_map={
                        cluster_name_map[cid]: cluster_colors[cid] for cid in cluster_ids
                    },
                    hover_data={
                        "nama_provinsi": True,
                        "jml_timbulan_tahun": ":,.2f",
                        "Cluster": True,
                    },
                    labels={
                        "jml_timbulan_tahun": "Timbulan (ton/tahun)",
                        "Wilayah": "Kabupaten/Kota",
                        "Cluster": "Cluster",
                    },
                    category_orders={"Wilayah": generation_data["Wilayah"].tolist()},
                )
                fig_generation.update_layout(
                    height=430,
                    margin=dict(l=5, r=8, t=10, b=5),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#FFFFFF",
                    font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT),
                    xaxis_title="Timbulan sampah (ton/tahun)",
                    yaxis_title="",
                    legend_title="Cluster",
                )
                fig_generation.update_yaxes(autorange="reversed")
                fig_generation.update_traces(marker_line_width=0)
                st.plotly_chart(fig_generation, use_container_width=True, config={"displayModeBar": False})
            else:
                st.warning("Data timbulan tahunan tidak tersedia untuk divisualisasikan.")

    with st.container(border=True):
        st.markdown('<div class="section-title">Jumlah Wilayah per Cluster</div>', unsafe_allow_html=True)
        st.caption("Distribusi wilayah diurutkan dari cluster dengan anggota terbanyak.")
        cluster_distribution = (
            dashboard_df["cluster"].value_counts()
            .sort_values(ascending=False)
            .rename_axis("cluster_id")
            .reset_index(name="Jumlah Wilayah")
        )
        cluster_distribution["Cluster"] = cluster_distribution["cluster_id"].map(cluster_name_map)
        cluster_distribution["Persentase"] = (
            cluster_distribution["Jumlah Wilayah"] / len(dashboard_df) * 100
            if len(dashboard_df) else 0
        )

        fig_cluster_distribution = px.pie(
            cluster_distribution,
            names="Cluster",
            values="Jumlah Wilayah",
            hole=0.60,
            color="Cluster",
            color_discrete_map={
                cluster_name_map[cid]: cluster_colors[cid] for cid in cluster_ids
            },
            custom_data=["Persentase"],
        )
        fig_cluster_distribution.update_traces(
            textposition="outside",
            texttemplate="%{label}<br>%{value} wilayah",
            hovertemplate="%{label}<br>%{value} wilayah<br>%{customdata[0]:.1f}%<extra></extra>",
            marker=dict(line=dict(color="#FFFFFF", width=3)),
            sort=False,
        )
        fig_cluster_distribution.update_layout(
            height=390,
            margin=dict(l=15, r=15, t=20, b=15),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT),
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
        )
        st.plotly_chart(fig_cluster_distribution, use_container_width=True, config={"displayModeBar": False})

    # ------------------------------------------------------------
    # 3. PETA PERSEBARAN
    # ------------------------------------------------------------
    st.write("")
    st.markdown('<div class="section-title">Peta Persebaran Cluster</div>', unsafe_allow_html=True)

    if dashboard_province != "Seluruh Indonesia":
        selected_keys = set(dashboard_df["region_key"].astype(str))
        map_features_dashboard = []
        for feature in map_geojson.get("features", []):
            feat = dict(feature)
            props = dict(feature.get("properties", {}))
            if (
                str(props.get("region_key", "")) not in selected_keys
                and props.get("cluster") is not None
            ):
                props["fill_color"] = [218, 226, 238, 75]
            feat["properties"] = props
            map_features_dashboard.append(feat)
        dashboard_geojson = {"type": "FeatureCollection", "features": map_features_dashboard}
    else:
        dashboard_geojson = map_geojson

    map_layer_dashboard = pdk.Layer(
        "GeoJsonLayer",
        data=dashboard_geojson,
        id="dashboard-cluster-layer",
        pickable=True,
        stroked=True,
        filled=True,
        extruded=False,
        get_fill_color="properties.fill_color",
        get_line_color=[255, 255, 255, 220],
        line_width_min_pixels=0.45,
        get_line_width=1,
        auto_highlight=True,
        highlight_color=[255, 255, 255, 120],
    )
    dashboard_deck = pdk.Deck(
        layers=[map_layer_dashboard],
        initial_view_state=pdk.ViewState(latitude=-2.5, longitude=118.0, zoom=3.0, pitch=0, bearing=0),
        tooltip={
            "html": (
                "<b>{nama_kabkota}</b><br/>"
                "Provinsi: {nama_provinsi}<br/>"
                "{cluster_label}<br/>"
                "Timbulan: {jml_timbulan_tahun} ton/tahun"
            ),
            "style": {
                "backgroundColor": "#172033",
                "color": "white",
                "borderRadius": "8px",
                "padding": "9px 11px",
            },
        },
        map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
    )

    map_col, legend_col = st.columns([2.25, 1], gap="medium")
    with map_col:
        with st.container(border=True):
            st.pydeck_chart(
                dashboard_deck,
                use_container_width=True,
                height=510,
                key=f"dashboard_overview_map_{local_province_slug(dashboard_province)}",
            )

    with legend_col:
        with st.container(border=True):
            st.markdown('<div class="section-title">Komposisi Cluster</div>', unsafe_allow_html=True)
            st.caption("Jumlah dan proporsi anggota pada cakupan terpilih.")
            cluster_counts_dashboard = dashboard_df["cluster"].value_counts().sort_values(ascending=False)
            for cid, count in cluster_counts_dashboard.items():
                cid = int(cid)
                color = cluster_colors[cid]
                share = (int(count) / len(dashboard_df) * 100) if len(dashboard_df) else 0
                st.markdown(
                    f"""
                    <div style="display:flex;align-items:center;gap:10px;padding:10px 0;border-bottom:1px solid #EDF2F7;">
                        <span style="width:13px;height:13px;border-radius:4px;background:{color};display:inline-block;flex-shrink:0;"></span>
                        <span style="flex:1;font-size:.84rem;color:{TEXT};font-weight:700;">{cluster_name(cid)}</span>
                        <span style="font-size:.8rem;color:{MUTED};font-weight:700;">{int(count):,} · {share:.1f}%</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ------------------------------------------------------------
    # 4. KARAKTERISTIK SETIAP CLUSTER
    # ------------------------------------------------------------
    st.write("")
    st.markdown('<div class="section-title">Karakteristik Setiap Cluster</div>', unsafe_allow_html=True)
    st.caption("Karakteristik diringkas dari profil rata-rata indikator pada model. Label cluster hanya menunjukkan kelompok kemiripan, bukan peringkat resmi kinerja.")

    characteristic_ids = sorted(cluster_ids)
    characteristic_cols = st.columns(2, gap="medium")
    for idx, cid in enumerate(characteristic_ids):
        with characteristic_cols[idx % 2]:
            count = int(dashboard_df["cluster"].eq(cid).sum())
            color = cluster_colors[cid]
            characteristic = cluster_characteristic_text(cid, profile)
            values = profile.loc[cid] if cid in profile.index else None

            metric_lines = ""
            if values is not None:
                for feature in features:
                    if feature in profile.columns:
                        metric_lines += (
                            f"<div style='display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid rgba(90,23,48,.16);'>"
                            f"<span>{html.escape(FEATURE_LABELS.get(feature, feature))}</span>"
                            f"<b>{fmt_number(values[feature])}%</b></div>"
                        )

            st.markdown(
                f"""
                <div style="background:#E0FFFF;border:2px solid {color};border-radius:14px;padding:16px 17px;margin-bottom:12px;box-shadow:0 3px 10px rgba(15,23,42,.035);">
                    <div style="display:flex;align-items:center;gap:9px;margin-bottom:8px;">
                        <span style="width:12px;height:12px;border-radius:4px;background:{color};display:inline-block;"></span>
                        <span style="font-size:1rem;font-weight:800;color:{TEXT};">{cluster_name(cid)}</span>
                        <span style="margin-left:auto;font-size:.72rem;color:{MUTED};font-weight:700;">{count:,} wilayah</span>
                    </div>
                    <div style="font-size:.79rem;line-height:1.55;color:#5A1730;margin-bottom:10px;">• {html.escape(characteristic)}</div>
                    {metric_lines}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "Catatan: profil cluster menggunakan nilai rata-rata dalam skala asli. Wilayah dalam cluster yang sama tetap dapat memiliki nilai indikator yang berbeda."
    )


# ============================================================
# 7. PREDIKSI CLUSTER + REKOMENDASI AWAL
# ============================================================
elif selected_page == "Prediksi Cluster":
    st.markdown('<div class="page-title">Prediksi Cluster</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Masukkan empat indikator kinerja untuk mengetahui cluster yang paling dekat dengan karakteristik input, melihat alasan pengelompokan, dan memperoleh saran tindak lanjut awal.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="info-box">Masukkan indikator dalam satuan persen (0–100). Model menerapkan Quantile Transformer dan Min-Max Scaling yang sama dengan proses pelatihan sebelum menghitung jarak input ke centroid K-Means.</div>',
        unsafe_allow_html=True,
    )
    st.write("")

    with st.form("cluster_prediction_form"):
        first_col, second_col = st.columns(2)
        input_values = {}

        for i, feature in enumerate(features):
            numeric_median = pd.to_numeric(df[feature], errors="coerce").median()
            default_value = float(numeric_median) if pd.notna(numeric_median) else 0.0
            with (first_col if i % 2 == 0 else second_col):
                input_values[feature] = st.number_input(
                    FEATURE_LABELS.get(feature, feature),
                    min_value=0.0,
                    max_value=100.0,
                    value=max(0.0, min(100.0, default_value)),
                    step=0.1,
                    help="Masukkan nilai indikator sesuai data wilayah.",
                )

        submitted = st.form_submit_button(
            "Prediksi Cluster",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        try:
            analysis = get_prediction_analysis(input_values, bundle, profile, features)
            st.session_state["prediction_result"] = {
                "input_values": input_values,
                "analysis": analysis,
            }
        except Exception as error:
            st.error(
                "Prediksi gagal. Pastikan struktur fitur dan artefak preprocessing "
                f"sama dengan model pelatihan. Detail: {error}"
            )

    if "prediction_result" in st.session_state:
        result = st.session_state["prediction_result"]
        predicted_cluster = int(result["analysis"]["predicted_cluster"])
        prediction_distance = result["analysis"]["selected_distance"]

        st.write("")
        with st.container(border=True):
            st.markdown('<div class="section-title">Hasil Prediksi</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div style="font-size:1.75rem;font-weight:800;color:{BLUE_DARK};margin:.4rem 0 1rem;">{cluster_name(predicted_cluster)}</div>',
                unsafe_allow_html=True,
            )

            explanation_cols = st.columns(2, gap="medium")
            with explanation_cols[0]:
                st.markdown('<div class="section-title">Mengapa Masuk ke Cluster Ini?</div>', unsafe_allow_html=True)
                st.write(
                    f"K-Means menempatkan input ke {cluster_name(predicted_cluster)} karena jarak Euclidean input terhadap centroid cluster tersebut merupakan yang paling kecil dibandingkan centroid cluster lainnya. Nilai jarak ke centroid terpilih pada ruang yang telah ditransformasi dan diskalakan adalah **{prediction_distance:.4f}**."
                )
                closest_features = result["analysis"]["closest_features"]
                if closest_features:
                    st.markdown("**Indikator yang paling dekat dengan karakteristik centroid:**")
                    for item in closest_features:
                        mean_text = (
                            f" rata-rata cluster {fmt_number(item['cluster_mean'])}%"
                            if not pd.isna(item["cluster_mean"]) else ""
                        )
                        st.markdown(
                            f"- **{html.escape(item['label'])}**: input {fmt_number(item['input'])}%{mean_text}."
                        )
                st.caption("Penentuan cluster didasarkan pada jarak Euclidean setelah Quantile Transformer dan Min-Max Scaling. Tiga indikator dengan selisih kontribusi jarak terkecil ditampilkan sebagai indikator yang paling dekat dengan centroid terpilih.")

            with explanation_cols[1]:
                st.markdown('<div class="section-title">Karakteristik Cluster Hasil Prediksi</div>', unsafe_allow_html=True)
                st.write(cluster_characteristic_text(predicted_cluster, profile))
                if predicted_cluster in profile.index:
                    pred_profile = profile.loc[predicted_cluster]
                    profile_lines = ""
                    for feature in features:
                        if feature in profile.columns:
                            profile_lines += (
                                f"<div style='display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid rgba(90,23,48,.16);'>"
                                f"<span>{html.escape(FEATURE_LABELS.get(feature, feature))}</span>"
                                f"<b>{fmt_number(pred_profile[feature])}%</b></div>"
                            )
                    st.markdown(profile_lines, unsafe_allow_html=True)

            with st.expander("Lihat jarak input ke seluruh centroid", expanded=False):
                distance_table = pd.DataFrame({
                    "Cluster": [cluster_name(i) for i in range(len(result["analysis"]["distances"]))],
                    "Jarak ke Centroid": result["analysis"]["distances"],
                }).sort_values("Jarak ke Centroid", ascending=True)
                distance_table["Jarak ke Centroid"] = distance_table["Jarak ke Centroid"].round(4)
                st.dataframe(distance_table, use_container_width=True, hide_index=True)

        st.write("")
        st.markdown('<div class="section-title">Saran Tindak Lanjut Awal</div>', unsafe_allow_html=True)
        st.caption("Saran berikut dibuat berdasarkan perbandingan input dengan median dataset penelitian. Saran ini bersifat arahan analitis awal dan bukan rekomendasi kebijakan otomatis.")
        for suggestion in make_recommendations(result["input_values"], df, features):
            st.markdown(
                f"""
                <div class="recommendation">
                    <div style="display:flex;justify-content:space-between;gap:12px;align-items:center;margin-bottom:5px;">
                        <b>{html.escape(suggestion['label'])}</b>
                        <span style="font-size:.72rem;font-weight:800;color:{BLUE_DARK};">{html.escape(suggestion['priority'])}</span>
                    </div>
                    <div style="font-size:.75rem;color:{MUTED};margin-bottom:6px;">
                        Input: <b>{fmt_number(suggestion['value'])}%</b> · Median dataset: <b>{fmt_number(suggestion['median'])}%</b>
                    </div>
                    <div>{html.escape(suggestion['detail'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown('<div class="section-title">Prediksi dari File CSV atau Excel</div>', unsafe_allow_html=True)
    st.caption("File harus memiliki empat kolom fitur berikut: " + ", ".join(features) + ". Format yang didukung: CSV dan Excel (.xlsx).")
    uploaded_file = st.file_uploader(
        "Unggah file untuk prediksi beberapa wilayah",
        type=["csv", "xlsx"],
        key="prediction_file_uploader",
    )

    if uploaded_file is not None:
        try:
            if uploaded_file.name.lower().endswith(".xlsx"):
                input_data = pd.read_excel(uploaded_file, engine="openpyxl")
            else:
                input_data = pd.read_csv(uploaded_file)

            missing_features = [feature for feature in features if feature not in input_data.columns]

            if missing_features:
                st.error("Kolom belum tersedia: " + ", ".join(missing_features))
            else:
                numeric_data = input_data[features].apply(pd.to_numeric, errors="coerce")
                if numeric_data.isna().any().any():
                    st.error("Kolom fitur harus berisi angka dan tidak boleh kosong.")
                elif ((numeric_data < 0) | (numeric_data > 100)).any().any():
                    st.error("Nilai semua fitur harus berada pada rentang 0 sampai 100.")
                else:
                    transformed = bundle["quantile_transformer"].transform(numeric_data)
                    scaled = bundle["minmax_scaler"].transform(transformed)
                    predicted = bundle["kmeans_model"].predict(scaled)
                    output_data = input_data.copy()
                    output_data["prediksi_cluster"] = predicted + 1
                    output_data["karakteristik_cluster"] = [
                        cluster_characteristic_text(int(cid), profile) for cid in predicted
                    ]

                    st.dataframe(output_data.head(30), use_container_width=True)

                    csv_data = output_data.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "Unduh hasil prediksi CSV",
                        data=csv_data,
                        file_name="hasil_prediksi_cluster.csv",
                        mime="text/csv",
                        type="secondary",
                    )

                    excel_buffer = BytesIO()
                    with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                        output_data.to_excel(writer, index=False, sheet_name="Hasil Prediksi")
                    excel_buffer.seek(0)
                    st.download_button(
                        "Unduh hasil prediksi Excel",
                        data=excel_buffer.getvalue(),
                        file_name="hasil_prediksi_cluster.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        type="primary",
                    )
        except ImportError:
            st.error("Library openpyxl belum tersedia. Jalankan `pip install openpyxl` lalu restart Streamlit.")
        except Exception as error:
            st.error(f"File tidak dapat diproses: {error}")


# ============================================================
# 8. CLUSTER - PETA INTERAKTIF, FILTER PROVINSI, KLIK POLIGON
# ============================================================
elif selected_page == "Cluster":
    st.markdown('<div class="page-title">Peta Persebaran Cluster</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Pilih provinsi dan klik poligon kabupaten/kota untuk melihat detail hasil segmentasi.</div>',
        unsafe_allow_html=True,
    )

    provinces = ["Seluruh Indonesia"] + sorted(
        df["nama_provinsi"].dropna().astype(str).unique().tolist()
    )
    selected_province = st.selectbox(
        "Pilih Provinsi",
        provinces,
        key="cluster_province_filter",
    )

    selected_cluster_filter = st.selectbox(
        "Filter Cluster",
        ["Semua Cluster"] + cluster_ids,
        format_func=lambda value: value if isinstance(value, str) else cluster_name(value),
        key="cluster_map_filter",
    )

    if selected_province == "Seluruh Indonesia":
        map_data = df.copy()
        features_for_province = map_geojson["features"]
        center_latitude, center_longitude, zoom_level = -2.5, 118.0, 3.0
    else:
        map_data = df[
            df["nama_provinsi"].astype(str) == selected_province
        ].copy()
        selected_keys = set(map_data["region_key"].astype(str))
        features_for_province = [
            feature for feature in map_geojson["features"]
            if str(feature.get("properties", {}).get("region_key", "")) in selected_keys
        ]
        center_latitude, center_longitude, zoom_level = -2.5, 118.0, 4.2

    if selected_cluster_filter != "Semua Cluster":
        selected_cid = int(selected_cluster_filter)
        muted_ids = set(cluster_ids) - {selected_cid}
    else:
        muted_ids = set()

    selected_geojson = {
        "type": "FeatureCollection",
        "features": features_for_province,
    }

    if map_data.empty or not features_for_province:
        st.warning("Tidak ditemukan poligon yang cocok untuk pilihan provinsi tersebut.")
    else:
        map_col, detail_col = st.columns([1.65, 1], gap="large")

        with map_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Peta Interaktif Kabupaten/Kota</div>', unsafe_allow_html=True)
            st.caption("Klik satu wilayah pada peta untuk menampilkan nama, provinsi, cluster, timbulan, dan empat indikator kinerja.")

            layer, _ = make_geojson_layer(selected_geojson, muted_cluster_ids=muted_ids)
            deck = pdk.Deck(
                layers=[layer],
                initial_view_state=pdk.ViewState(
                    latitude=center_latitude,
                    longitude=center_longitude,
                    zoom=zoom_level,
                    pitch=0,
                    bearing=0,
                ),
                tooltip={
                    "html": (
                        "<b>{nama_kabkota}</b><br/>"
                        "Provinsi: {nama_provinsi}<br/>"
                        "{cluster_label}<br/>"
                        "Timbulan: {jml_timbulan_tahun} ton/tahun"
                    ),
                    "style": {
                        "backgroundColor": "#172033",
                        "color": "white",
                    },
                },
                map_style=None,
            )

            map_key = f"cluster_map_{local_province_slug(selected_province)}"
            map_event = st.pydeck_chart(
                deck,
                width="stretch",
                height=585,
                key=map_key,
                on_select="rerun",
                selection_mode="single-object",
            )
            st.markdown("</div>", unsafe_allow_html=True)

        region_key_selected = extract_selected_region_key(map_event)

        with detail_col:
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.markdown('<div class="section-title">Detail Wilayah Terpilih</div>', unsafe_allow_html=True)

            if region_key_selected:
                selected_rows = map_data[
                    map_data["region_key"].astype(str) == region_key_selected
                ]
            else:
                selected_rows = pd.DataFrame()

            if not selected_rows.empty:
                show_region_detail(selected_rows.iloc[0], features)
            elif region_key_selected:
                st.info(
                    "Poligon yang dipilih tidak memiliki pasangan data SIPSN pada "
                    "dataset penelitian. Karena itu wilayah tersebut tidak memiliki label cluster."
                )
            else:
                st.info(
                    "Klik poligon kabupaten/kota pada peta. Detail wilayah akan "
                    "ditampilkan pada panel ini."
                )

                cluster_counts = map_data["cluster"].value_counts().sort_index()
                st.markdown("**Jumlah anggota cluster pada provinsi terpilih**")
                for cid, count in cluster_counts.items():
                    st.markdown(
                        f'<div class="detail-row"><span class="detail-label">{cluster_name(cid)}</span>'
                        f'<span class="detail-value">{int(count)} wilayah</span></div>',
                        unsafe_allow_html=True,
                    )
            st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(
        '<div class="info-box">Wilayah abu-abu menunjukkan poligon yang tidak memiliki pasangan data pada dataset SIPSN. Wilayah tersebut tidak diberi label cluster.</div>',
        unsafe_allow_html=True,
    )


# ============================================================
# 9. DATA WILAYAH - FILTER DAN DOWNLOAD CSV
# ============================================================
elif selected_page == "Data Wilayah":
    st.markdown('<div class="page-title">Data Wilayah</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Cari, filter, lihat, dan unduh data indikator serta hasil cluster kabupaten/kota.</div>',
        unsafe_allow_html=True,
    )

    search_col, province_col, cluster_col = st.columns([1.25, 1, 1])

    with search_col:
        search_text = st.text_input(
            "Cari Kabupaten/Kota",
            placeholder="Masukkan nama wilayah",
        )
    with province_col:
        province_options = ["Semua Provinsi"] + sorted(
            df["nama_provinsi"].dropna().astype(str).unique().tolist()
        )
        province_filter = st.selectbox("Provinsi", province_options)
    with cluster_col:
        cluster_filter = st.selectbox(
            "Cluster",
            ["Semua Cluster"] + cluster_ids,
            format_func=lambda value: value if isinstance(value, str) else cluster_name(value),
        )

    filtered_data = df.copy()

    if search_text.strip():
        search_mask = (
            filtered_data["nama_kabkota"].astype(str).str.contains(
                search_text, case=False, na=False
            )
            | filtered_data["nama_provinsi"].astype(str).str.contains(
                search_text, case=False, na=False
            )
        )
        filtered_data = filtered_data[search_mask]

    if province_filter != "Semua Provinsi":
        filtered_data = filtered_data[
            filtered_data["nama_provinsi"].astype(str) == province_filter
        ]

    if cluster_filter != "Semua Cluster":
        filtered_data = filtered_data[
            filtered_data["cluster"] == int(cluster_filter)
        ]

    display_columns = [
        "nama_kabkota",
        "nama_provinsi",
        "jml_timbulan_tahun",
        "cluster",
        *features,
    ]
    export_data = filtered_data[display_columns].copy()
    export_data["cluster"] = export_data["cluster"].apply(cluster_name)
    export_data = export_data.rename(columns={
        "nama_kabkota": "Kabupaten/Kota",
        "nama_provinsi": "Provinsi",
        "jml_timbulan_tahun": "Timbulan Sampah (ton/tahun)",
        "cluster": "Cluster",
        **{feature: FEATURE_LABELS.get(feature, feature) for feature in features},
    })

    st.markdown(
        f'<div class="info-box">Menampilkan <b>{len(filtered_data):,}</b> dari <b>{len(df):,}</b> wilayah pada dataset penelitian.</div>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.dataframe(
        export_data,
        use_container_width=True,
        height=490,
        hide_index=True,
    )

    st.download_button(
        "Unduh Data Wilayah (CSV)",
        data=export_data.to_csv(index=False).encode("utf-8-sig"),
        file_name="data_wilayah_cluster_sipsn_2025.csv",
        mime="text/csv",
        type="primary",
    )


# ============================================================
# 10. TENTANG APLIKASI
# ============================================================
elif selected_page == "Tentang Aplikasi":
    st.markdown(
        '<div class="about-hero"><div class="about-kicker">✦ SIPSN INSIGHT · CAPSTONE PROJECT</div>'
        '<div class="about-hero-title">Mengenal Aplikasi SIPSN Insight</div>'
        '<p class="about-hero-text">Pilih bagian di bawah untuk melihat informasi yang lebih lengkap mengenai aplikasi.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Informasi Aplikasi</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-caption">Tampilan awal dibuat ringkas. Klik judul untuk membuka detail.</div>', unsafe_allow_html=True)

    about_items = [
        ("🎯", "Tujuan Aplikasi",
         "<p>Aplikasi SIPSN Insight digunakan untuk menyajikan dan mengeksplorasi hasil segmentasi kabupaten/kota di Indonesia berdasarkan karakteristik kinerja pengelolaan sampah tahun 2025.</p>"
         "<ul><li>Melihat ringkasan data pengelolaan sampah.</li><li>Mengetahui persebaran dan karakteristik setiap cluster.</li><li>Mengeksplorasi wilayah melalui tabel dan peta interaktif.</li><li>Mencoba prediksi cluster berdasarkan empat indikator penelitian.</li></ul>"),
        ("📊", "Sumber Data",
         f"<p>Data penelitian bersumber dari <b>Sistem Informasi Pengelolaan Sampah Nasional (SIPSN)</b>.</p>"
         f"<ul><li><b>Tahun:</b> {bundle.get('tahun_analisis', 2025)}</li><li><b>Periode:</b> {bundle.get('periode_analisis', 2)} (Juli–Desember)</li><li><b>Wilayah:</b> {total_regions:,} kabupaten/kota</li></ul>"
         f'<p>Data dapat diakses melalui <a href="https://sampahnasional.kemenlh.go.id/portal-indikatif/data/capaian" target="_blank">SIPSN – Data Capaian Pengelolaan Sampah</a>.</p>'),
        ("♻️", "Indikator Penelitian",
         "<p>Empat indikator digunakan sebagai fitur clustering:</p>"
         "<div class='about-mini-grid'><div><b>01</b><span>Persentase Pengurangan</span></div>"
         "<div><b>02</b><span>Persentase Penanganan</span></div>"
         "<div><b>03</b><span>Recycling Rate</span></div>"
         "<div><b>04</b><span>Persentase Open Dumping</span></div></div>"
         "<p class='about-note'>Keempat indikator digunakan untuk membentuk kelompok wilayah berdasarkan kemiripan karakteristik kinerja pengelolaan sampah.</p>"),
        ("⚙️", "Metode Pengolahan",
         "<p>Tahapan pengolahan data dilakukan secara berurutan sebelum menghasilkan segmentasi K-Means.</p>"
         "<div class='method-flow'>"
         "<div class='flow-step'><b>01</b><span>Data</span><small>SIPSN 2025</small></div><div class='flow-arrow'>→</div>"
         "<div class='flow-step'><b>02</b><span>Preprocessing</span><small>Pemeriksaan &amp; persiapan data</small></div><div class='flow-arrow'>→</div>"
         "<div class='flow-step'><b>03</b><span>Feature Engineering</span><small>Pembentukan open dumping</small></div><div class='flow-arrow'>→</div>"
         "<div class='flow-step'><b>04</b><span>Transformasi</span><small>Quantile Transformer</small></div><div class='flow-arrow'>→</div>"
         "<div class='flow-step'><b>05</b><span>Scaling</span><small>Min-Max Scaling</small></div><div class='flow-arrow'>→</div>"
         "<div class='flow-step'><b>06</b><span>K-Means</span><small>Segmentasi wilayah</small></div></div>"
         "<div class='method-evaluation'><b>Evaluasi jumlah cluster:</b> Elbow · Silhouette · Calinski-Harabasz · Davies-Bouldin · keseimbangan ukuran cluster</div>"),
        ("🧠", "Informasi Model",
         f"<ul><li><b>Jumlah cluster:</b> {bundle.get('k_final', total_clusters)}</li>"
         f"<li><b>Random state:</b> {bundle.get('random_state', 'tidak dicantumkan')}</li>"
         "<li><b>Algoritma:</b> K-Means Clustering</li></ul>"
         "<p>Input baru diproses menggunakan preprocessing yang sama dengan data pelatihan, kemudian ditempatkan pada cluster berdasarkan kedekatannya terhadap centroid K-Means.</p>"),
        ("🗺️", "Eksplorasi Wilayah",
         "<ul><li><b>Dashboard:</b> ringkasan, visualisasi, dan distribusi cluster.</li><li><b>Cluster:</b> peta interaktif kabupaten/kota.</li><li><b>Data Wilayah:</b> pencarian, filter, dan pengunduhan data.</li></ul>"
         "<p>Informasi geografis digunakan untuk visualisasi hasil clustering dan bukan sebagai fitur pembentuk cluster.</p>"),
        ("⚠️", "Catatan Penggunaan",
         "<ul><li>Cluster menunjukkan kelompok wilayah berdasarkan kemiripan indikator, bukan peringkat resmi pemerintah daerah.</li><li>Wilayah dalam satu cluster tetap dapat memiliki nilai indikator yang berbeda.</li><li>Hasil prediksi dan saran tindak lanjut bersifat informatif dan analitis.</li><li>Interpretasi perlu mempertimbangkan kondisi wilayah dan kebijakan yang berlaku.</li></ul>"),
        ("💡", "Cara Menggunakan",
         "<div class='use-steps'><div><b>01</b><span>Buka Dashboard</span><small>Lihat ringkasan dan visualisasi.</small></div>"
         "<div><b>02</b><span>Eksplorasi Cluster</span><small>Amati peta dan karakteristik kelompok.</small></div>"
         "<div><b>03</b><span>Cek Data Wilayah</span><small>Gunakan pencarian dan filter.</small></div>"
         "<div><b>04</b><span>Prediksi</span><small>Masukkan indikator atau unggah CSV/Excel.</small></div></div>"),
    ]

    st.markdown("""
    <style>
    .about-detail { color:#334155; line-height:1.65; font-size:.86rem; }
    .about-detail ul { margin:.35rem 0 .5rem 1.15rem; padding:0; }
    .about-detail li { margin:.35rem 0; }
    .about-mini-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px; margin:12px 0; }
    .about-mini-grid div { background:#F8FAFC; border:1px solid #DCE5F0; border-radius:10px; padding:10px 12px; display:flex; align-items:center; gap:9px; }
    .about-mini-grid b { color:#2563EB; font-size:.72rem; }
    .about-mini-grid span { font-weight:700; color:#334155; font-size:.8rem; }
    .about-note { margin-top:10px; color:#64748B; font-size:.78rem; }
    .method-flow { display:flex; align-items:stretch; gap:6px; overflow-x:auto; padding:8px 2px 12px; }
    .flow-step { min-width:122px; flex:1; background:#F8FAFC; border:1px solid #CBD5E1; border-radius:10px; padding:10px; display:flex; flex-direction:column; gap:3px; }
    .flow-step b { color:#2563EB; font-size:.7rem; }
    .flow-step span { color:#172033; font-weight:800; font-size:.78rem; }
    .flow-step small { color:#64748B; font-size:.67rem; line-height:1.35; }
    .flow-arrow { display:flex; align-items:center; justify-content:center; color:#2563EB; font-weight:800; min-width:16px; }
    .method-evaluation { margin-top:8px; background:#EFF6FF; border:1px solid #BFDBFE; border-radius:9px; padding:10px 12px; color:#334155; font-size:.77rem; }
    .use-steps { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px; }
    .use-steps div { background:#F8FAFC; border:1px solid #DCE5F0; border-radius:10px; padding:10px 12px; }
    .use-steps b { color:#2563EB; margin-right:7px; font-size:.72rem; }
    .use-steps span { color:#172033; font-weight:800; font-size:.8rem; }
    .use-steps small { display:block; color:#64748B; margin-top:4px; font-size:.7rem; line-height:1.4; }
    @media(max-width:700px) { .about-mini-grid,.use-steps { grid-template-columns:1fr; } }
    </style>
    """, unsafe_allow_html=True)

    for icon, title, content in about_items:
        with st.expander(f"{icon}  {title}", expanded=False):
            st.markdown(f'<div class="about-detail">{content}</div>', unsafe_allow_html=True)


# FOOTER
# ============================================================
st.markdown(
    f'<div style="text-align:center;color:{MUTED};font-size:.72rem;padding:25px 0 8px;">'
    f'Azhara Kumala Dewi · Capstone Project · Program Studi Sains Data</div>',
    unsafe_allow_html=True,
)
