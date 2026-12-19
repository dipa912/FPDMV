import os
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except Exception:
    HAS_XGB = False


# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="Stroke Risk Intelligence — Clinical Predictive Dashboard",
    page_icon="●",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ==========================================
# SISTEM WARNA & EDITORIAL CSS (CLINICAL LIGHT THEME)
# ==========================================
COLORS = {
    "bg": "#F6F8FA",
    "surface": "#FFFFFF",
    "border": "#E2E8F0",
    "ink": "#0F172A",
    "ink_muted": "#475569",
    "ink_subtle": "#64748B",
    "primary": "#0F4C5C",
    "primary_mid": "#1A657A",
    "crimson": "#D63B4C",
    "crimson_soft": "#FEF2F2",
    "crimson_border": "#FECDD3",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
    "amber_border": "#FDE68A",
    "teal": "#0D9488",
    "teal_soft": "#F0FDFA",
    "teal_border": "#99F6E4",
    "slate_muted": "#CBD5E1",
    "slate_line": "#94A3B8",
}

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: #0F172A;
    }

    .stApp {
        background-color: #F6F8FA;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {background: rgba(246, 248, 250, 0.85);}

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(125deg, #0B253A 0%, #103B52 55%, #175C6E 100%);
        border-radius: 16px;
        padding: 2rem 2.25rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 8px 24px rgba(11, 37, 58, 0.12);
    }
    .hero-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #7DD3FC;
        margin-bottom: 0.6rem;
        font-weight: 600;
    }
    .hero-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 2.05rem;
        font-weight: 800;
        line-height: 1.2;
        letter-spacing: -0.025em;
        margin: 0 0 0.65rem 0;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.96rem;
        line-height: 1.55;
        color: #CBD5E1;
        max-width: 840px;
        margin: 0 0 1.1rem 0;
    }
    .hero-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.55rem;
    }
    .hero-chip {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: #E2E8F0;
        font-size: 0.76rem;
        font-weight: 500;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.15rem 1.3rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        height: 100%;
    }
    .kpi-top-bar {
        height: 3px;
        width: 34px;
        border-radius: 99px;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.75rem;
        font-weight: 700;
        line-height: 1.15;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #475569;
    }

    /* Section Header */
    .section-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #0F4C5C;
        margin-bottom: 0.15rem;
    }
    .section-title {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.26rem;
        font-weight: 700;
        letter-spacing: -0.015em;
        color: #0F172A;
        margin: 0 0 0.25rem 0;
    }
    .section-desc {
        font-size: 0.88rem;
        color: #475569;
        margin-bottom: 1rem;
    }

    /* Surface Panel */
    .panel-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }

    /* Inspector Header */
    .inspector-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.85rem;
        padding-bottom: 0.85rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .inspector-name {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.5rem;
        font-weight: 800;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.02em;
    }

    /* Status Pill Badges */
    .badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.34rem 0.82rem;
        border-radius: 999px;
        letter-spacing: 0.02em;
    }
    .badge-high {
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECDD3;
    }
    .badge-mid {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .badge-low {
        background: #F0FDFA;
        color: #0F766E;
        border: 1px solid #99F6E4;
    }
    .badge-neutral {
        background: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
    }

    /* Indicator Tile with Delta Pill */
    .ind-tile {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.92rem 1rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .ind-label {
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        margin-bottom: 0.25rem;
    }
    .ind-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.4rem;
    }
    .delta-pill {
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.16rem 0.55rem;
        border-radius: 999px;
    }
    .delta-bad {
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECDD3;
    }
    .delta-good {
        background: #F0FDFA;
        color: #0F766E;
        border: 1px solid #99F6E4;
    }
    .delta-neutral {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
    }

    /* Hint Strip */
    .hint-strip {
        background: #F0F9FF;
        border: 1px solid #BAE6FD;
        border-left: 4px solid #0284C7;
        border-radius: 10px;
        padding: 0.72rem 1rem;
        font-size: 0.85rem;
        color: #0C4A6E;
    }

    /* Tabs Styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #FFFFFF;
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1.2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 42px;
        padding: 0 1.15rem;
        border-radius: 8px;
        font-weight: 600;
        font-size: 0.88rem;
        color: #475569;
        background: transparent;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: #0F4C5C !important;
        color: #FFFFFF !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }

    /* Preset Buttons */
    div.stButton > button {
        border-radius: 10px;
        border: 1px solid #CBD5E1;
        background: #FFFFFF;
        color: #0F172A;
        font-weight: 600;
        font-size: 0.84rem;
        padding: 0.55rem 0.9rem;
        transition: all 0.15s ease;
    }
    div.stButton > button:hover {
        border-color: #0F4C5C;
        color: #0F4C5C;
        background: #F0F9FF;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# KONSTANTA KOLOM & BENCHMARK NOTEBOOK
# ==========================================
CAT_COLS = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

DEFAULT_FEATURE_COLS = [
    "age",
    "hypertension",
    "heart_disease",
    "avg_glucose_level",
    "bmi",
    "gender_Male",
    "ever_married_Yes",
    "work_type_Never_worked",
    "work_type_Private",
    "work_type_Self-employed",
    "work_type_children",
    "Residence_type_Urban",
    "smoking_status_formerly smoked",
    "smoking_status_never smoked",
    "smoking_status_smokes",
]

FEATURE_LABELS_ID = {
    "age": "Usia",
    "hypertension": "Hipertensi",
    "heart_disease": "Penyakit Jantung",
    "avg_glucose_level": "Kadar Glukosa",
    "bmi": "Indeks Massa Tubuh (BMI)",
    "gender_Male": "Jenis Kelamin: Laki-laki",
    "ever_married_Yes": "Pernah Menikah",
    "work_type_Never_worked": "Pekerjaan: Belum Bekerja",
    "work_type_Private": "Pekerjaan: Swasta",
    "work_type_Self-employed": "Pekerjaan: Wiraswasta",
    "work_type_children": "Pekerjaan: Anak-anak",
    "Residence_type_Urban": "Tempat Tinggal: Perkotaan",
    "smoking_status_formerly smoked": "Mantan Perokok",
    "smoking_status_never smoked": "Tidak Pernah Merokok",
    "smoking_status_smokes": "Perokok Aktif",
}

CV_BASELINE_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Recall": [0.794, 0.106, 0.136],
        "Precision": [0.136, 0.112, 0.172],
        "F1-Score": [0.232, 0.108, 0.150],
        "ROC-AUC": [0.837, 0.787, 0.786],
    }
).set_index("Model")

TUNING_SUMMARY_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Parameter Terbaik (GridSearchCV)": [
            "C = 0.01",
            "n_estimators = 200, max_depth = 5, min_samples_leaf = 20",
            "n_estimators = 200, max_depth = 2, learning_rate = 0.05",
        ],
        "F2-Score (5-Fold CV)": [0.412, 0.373, 0.336],
    }
).set_index("Model")

TEST_EVAL_BENCHMARK_DF = pd.DataFrame(
    {
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Accuracy": [0.738, 0.672, 0.780],
        "Recall": [0.800, 0.820, 0.700],
        "Precision": [0.134, 0.112, 0.143],
        "F1-Score": [0.230, 0.197, 0.237],
        "ROC-AUC": [0.840, 0.808, 0.826],
    }
).set_index("Model")


# ==========================================
# HELPER STYLING PLOTLY
# ==========================================
def apply_editorial_layout(fig: go.Figure, height: int = 400, legend_top: bool = True) -> go.Figure:
    layout_kwargs = dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#1E293B"),
        margin=dict(l=18, r=18, t=38, b=18),
        hoverlabel=dict(
            bgcolor="#0F172A",
            bordercolor="#0F172A",
            font=dict(family="Inter, sans-serif", size=12, color="#FFFFFF"),
        ),
        xaxis=dict(
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            zerolinecolor="#E2E8F0",
            title_font=dict(size=12, color="#475569"),
        ),
        yaxis=dict(
            gridcolor="#F1F5F9",
            linecolor="#CBD5E1",
            zerolinecolor="#E2E8F0",
            title_font=dict(size=12, color="#475569"),
        ),
    )
    if legend_top:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11.5, color="#334155"),
        )
    fig.update_layout(**layout_kwargs)
    return fig


# ==========================================
# PEMUATAN DATA & PEMODELAN
# ==========================================
def clean_stroke_dataframe(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    if "id" in df.columns:
        df = df.rename(columns={"id": "patient_id"})
    elif "patient_id" not in df.columns:
        df["patient_id"] = np.arange(1, len(df) + 1)

    if "gender" in df.columns:
        df = df[df["gender"] != "Other"].copy()
    if "bmi" in df.columns:
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
        df["bmi"] = df["bmi"].fillna(df["bmi"].median())
    return df.reset_index(drop=True)


@st.cache_data
def load_clean_data() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    candidates = [
        "dataset_stroke_bersih.xlsx",
        "healthcare-dataset-stroke-data.csv",
        "healthcare-dataset-stroke-data (1).csv",
    ]
    for path in candidates:
        if os.path.exists(path):
            raw = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path)
            return clean_stroke_dataframe(raw), path
    return None, None


def prepare_model_matrix(df_clean: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    cols_to_drop = [
        c
        for c in ["patient_id", "stroke_prob", "risk_tier", "stroke_label", "age_group"]
        if c in df_clean.columns
    ]
    base_df = df_clean.drop(columns=cols_to_drop)
    df_model = pd.get_dummies(base_df, columns=CAT_COLS, drop_first=True, dtype=int)
    X = df_model.drop(columns="stroke")
    y = df_model["stroke"]
    return X, y


@st.cache_resource
def load_models_and_artifacts(df_clean: Optional[pd.DataFrame]):
    if df_clean is None:
        return None, {}, DEFAULT_FEATURE_COLS, None, None, None, None

    X, y = prepare_model_matrix(df_clean)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    lr_model = None
    feature_cols = list(X.columns)
    if os.path.exists("model_stroke_lr.pkl") and os.path.exists("kolom_fitur.pkl"):
        try:
            loaded_lr = joblib.load("model_stroke_lr.pkl")
            loaded_cols = list(joblib.load("kolom_fitur.pkl"))
            _ = loaded_lr.predict_proba(X_test.reindex(columns=loaded_cols, fill_value=0).iloc[:2])
            lr_model = loaded_lr
            feature_cols = loaded_cols
        except Exception:
            lr_model = None

    if lr_model is None:
        lr_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                ("model", LogisticRegression(C=0.01, max_iter=1000)),
            ]
        )
        lr_model.fit(X_train, y_train)

    X_train_aligned = X_train.reindex(columns=feature_cols, fill_value=0)
    X_test_aligned = X_test.reindex(columns=feature_cols, fill_value=0)

    rf_model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("smote", SMOTE(random_state=42)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=5,
                    min_samples_leaf=20,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_model.fit(X_train_aligned, y_train)

    models_dict: Dict[str, Pipeline] = {
        "Logistic Regression": lr_model,
        "Random Forest": rf_model,
    }

    if HAS_XGB:
        xgb_model = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("smote", SMOTE(random_state=42)),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=200,
                        max_depth=2,
                        learning_rate=0.05,
                        random_state=42,
                        eval_metric="logloss",
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        xgb_model.fit(X_train_aligned, y_train)
        models_dict["XGBoost"] = xgb_model

    mi_scores = pd.Series(
        mutual_info_classif(X_train_aligned, y_train, random_state=42),
        index=feature_cols,
    ).sort_values(ascending=True)

    return (
        lr_model,
        models_dict,
        feature_cols,
        X_test_aligned,
        y_test,
        mi_scores,
        X.reindex(columns=feature_cols, fill_value=0),
    )


def classify_risk_tier(prob: float) -> str:
    if prob >= 0.50:
        return "Risiko Tinggi"
    if prob >= 0.25:
        return "Risiko Sedang"
    return "Risiko Rendah"


def build_input_row(
    age: float,
    hypertension: int,
    heart_disease: int,
    avg_glucose_level: float,
    bmi: float,
    gender: str,
    ever_married: str,
    work_type: str,
    residence_type: str,
    smoking_status: str,
    feature_cols: List[str],
) -> pd.DataFrame:
    row = {col: 0 for col in feature_cols}
    row["age"] = age
    row["hypertension"] = hypertension
    row["heart_disease"] = heart_disease
    row["avg_glucose_level"] = avg_glucose_level
    row["bmi"] = bmi

    if gender == "Male" and "gender_Male" in row:
        row["gender_Male"] = 1
    if ever_married == "Yes" and "ever_married_Yes" in row:
        row["ever_married_Yes"] = 1
    if f"work_type_{work_type}" in row:
        row[f"work_type_{work_type}"] = 1
    if residence_type == "Urban" and "Residence_type_Urban" in row:
        row["Residence_type_Urban"] = 1
    if f"smoking_status_{smoking_status}" in row:
        row[f"smoking_status_{smoking_status}"] = 1

    return pd.DataFrame([row], columns=feature_cols)


def compute_radar_scores(row_like: Dict[str, float], df_ref: pd.DataFrame) -> List[float]:
    age_norm = float(np.clip((row_like["age"] / df_ref["age"].max()) * 100, 0, 100))
    glu_min, glu_max = float(df_ref["avg_glucose_level"].min()), float(df_ref["avg_glucose_level"].max())
    glu_norm = float(np.clip(((row_like["avg_glucose_level"] - glu_min) / (glu_max - glu_min)) * 100, 0, 100))
    bmi_norm = float(np.clip(((row_like["bmi"] - 12.0) / (55.0 - 12.0)) * 100, 0, 100))
    hyp_norm = float(row_like["hypertension"]) * 100.0
    hd_norm = float(row_like["heart_disease"]) * 100.0
    prob_norm = float(row_like["stroke_prob"]) * 100.0
    return [age_norm, glu_norm, bmi_norm, hyp_norm, hd_norm, prob_norm]


def make_radar_chart(
    series_list: List[Tuple[str, List[float], str, str, bool]],
    height: int = 360,
) -> go.Figure:
    axes_labels = [
        "Usia",
        "Glukosa",
        "BMI",
        "Hipertensi",
        "Penyakit Jantung",
        "Skor Risiko",
    ]
    fig = go.Figure()
    for name, vals, color, dash_style, do_fill in series_list:
        r_closed = vals + [vals[0]]
        theta_closed = axes_labels + [axes_labels[0]]
        rgba_fill = f"rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.16)"
        fig.add_trace(
            go.Scatterpolar(
                r=r_closed,
                theta=theta_closed,
                name=name,
                fill="toself" if do_fill else "none",
                fillcolor=rgba_fill if do_fill else None,
                line=dict(color=color, width=2.4 if do_fill else 1.8, dash=dash_style),
                marker=dict(size=5, color=color),
                hovertemplate="<b>%{theta}</b>: %{r:.1f}/100<extra>" + name + "</extra>",
            )
        )
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
        margin=dict(l=48, r=48, t=32, b=42),
        polar=dict(
            bgcolor="#FFFFFF",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickvals=[0, 25, 50, 75, 100],
                gridcolor="#E2E8F0",
                linecolor="#E2E8F0",
                tickfont=dict(size=9.5, color="#94A3B8"),
            ),
            angularaxis=dict(
                gridcolor="#E2E8F0",
                linecolor="#CBD5E1",
                tickfont=dict(size=11, color="#1E293B"),
            ),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.10,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
    )
    return fig


# ==========================================
# INISIALISASI DATA & MODEL
# ==========================================
df_clean, data_source = load_clean_data()
if df_clean is None:
    st.error(
        "Dataset tidak ditemukan. Pastikan `healthcare-dataset-stroke-data.csv` atau "
        "`dataset_stroke_bersih.xlsx` berada di folder yang sama dengan `app.py`."
    )
    st.stop()

lr_model, models_dict, feature_cols, X_test, y_test, mi_scores, X_full = load_models_and_artifacts(df_clean)

df_enriched = df_clean.copy()
df_enriched["stroke_prob"] = lr_model.predict_proba(X_full)[:, 1]
df_enriched["risk_tier"] = df_enriched["stroke_prob"].apply(classify_risk_tier)
df_enriched["stroke_label"] = df_enriched["stroke"].map({0: "Non-Stroke", 1: "Stroke"})
df_enriched["age_group"] = pd.cut(
    df_enriched["age"],
    bins=[0, 30, 45, 60, 75, 100],
    labels=["<= 30 thn", "31-45 thn", "46-60 thn", "61-75 thn", "> 75 thn"],
)

pop_means = {
    "age": float(df_enriched["age"].mean()),
    "avg_glucose_level": float(df_enriched["avg_glucose_level"].mean()),
    "bmi": float(df_enriched["bmi"].mean()),
    "hypertension": float(df_enriched["hypertension"].mean()),
    "heart_disease": float(df_enriched["heart_disease"].mean()),
    "stroke_prob": float(df_enriched["stroke_prob"].mean()),
}
stroke_subset = df_enriched[df_enriched["stroke"] == 1]
nonstroke_subset = df_enriched[df_enriched["stroke"] == 0]
stroke_means = {k: float(stroke_subset[k].mean()) for k in pop_means}
nonstroke_means = {k: float(nonstroke_subset[k].mean()) for k in pop_means}


# ==========================================
# HERO HEADER + 4 KPI CARDS
# ==========================================
total_n = len(df_enriched)
n_stroke = int(df_enriched["stroke"].sum())
pct_stroke = (n_stroke / total_n) * 100
n_high_risk = int((df_enriched["risk_tier"] == "Risiko Tinggi").sum())
pct_high_risk = (n_high_risk / total_n) * 100

lr_test_prob = lr_model.predict_proba(X_test)[:, 1]
lr_recall = recall_score(y_test, lr_test_prob >= 0.5)
lr_auc = roc_auc_score(y_test, lr_test_prob)

st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-eyebrow">STROKE RISK INTELLIGENCE &middot; CLINICAL PREDICTIVE DASHBOARD</div>
        <h1 class="hero-title">Prediksi Risiko Stroke Berbasis SMOTE &amp; Optimasi F2-Score</h1>
        <p class="hero-sub">
            Sistem eksplorasi klinis dan simulasi skrining risiko stroke berbasis <em>machine learning</em>
            yang membandingkan Logistic Regression, Random Forest, dan XGBoost pada data tidak seimbang
            (5.109 profil pasien &amp; 10 indikator klinis-demografis).
        </p>
        <div class="hero-meta-row">
            <span class="hero-chip">Dataset: Stroke Prediction (Kaggle)</span>
            <span class="hero-chip">Pipeline: StandardScaler &rarr; SMOTE &rarr; Model</span>
            <span class="hero-chip">Validasi: Stratified 5-Fold CV</span>
            <span class="hero-chip">Model Terpilih: Logistic Regression (C = 0.01)</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top-bar" style="background:#0F4C5C;"></div>
            <div class="kpi-label">Total Pasien Dianalisis</div>
            <div class="kpi-value">{total_n:,}</div>
            <div class="kpi-sub">Data bersih pasca-imputasi median BMI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top-bar" style="background:#D63B4C;"></div>
            <div class="kpi-label">Kasus Stroke Aktual</div>
            <div class="kpi-value" style="color:#D63B4C;">{n_stroke} Pasien</div>
            <div class="kpi-sub">{pct_stroke:.2f}% proporsi minoritas (rasio 95:5)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top-bar" style="background:#D97706;"></div>
            <div class="kpi-label">Stratifikasi Risiko Tinggi</div>
            <div class="kpi-value">{n_high_risk:,}</div>
            <div class="kpi-sub">{pct_high_risk:.1f}% populasi dengan P(Stroke) &ge; 50%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-top-bar" style="background:#0D9488;"></div>
            <div class="kpi-label">Performa Terbaik (LR)</div>
            <div class="kpi-value" style="color:#0D9488;">{lr_auc:.3f}</div>
            <div class="kpi-sub">ROC-AUC Uji &middot; Recall {lr_recall*100:.0f}% (40/50 kasus)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)


# ==========================================
# NAVIGASI 4 TAB HORIZONTAL
# ==========================================
tab_inspector, tab_eda, tab_eval, tab_sim = st.tabs(
    [
        "Inspektor Pasien & Peta Risiko",
        "Eksplorasi Populasi (EDA)",
        "Evaluasi & Perbandingan Model",
        "Simulator Prediksi Risiko",
    ]
)


# ==========================================
# TAB 1: INSPEKTOR PASIEN & PETA RISIKO
# ==========================================
with tab_inspector:
    c_ctrl1, c_ctrl2 = st.columns([1.2, 2.2])
    with c_ctrl1:
        view_mode = st.radio(
            "Pewarnaan Peta Risiko Klinis:",
            ["Stratifikasi Risiko Model", "Label Aktual (Stroke vs Non-Stroke)"],
            horizontal=True,
        )
    with c_ctrl2:
        st.markdown(
            """
            <div class="hint-strip">
                <strong>Peta Risiko Klinis:</strong> Sebaran pasien pada dimensi dua faktor terkuat
                (<strong>Usia</strong> vs <strong>Kadar Glukosa</strong>). Gunakan panel Inspektor di bawah
                untuk membedah indikator pasien secara mendalam terhadap rata-rata populasi.
            </div>
            """,
            unsafe_allow_html=True,
        )

    non_stroke_vis = nonstroke_subset.sample(n=min(1600, len(nonstroke_subset)), random_state=42)
    map_df = pd.concat([non_stroke_vis, stroke_subset], ignore_index=True)

    if view_mode == "Stratifikasi Risiko Model":
        color_col = "risk_tier"
        color_map = {
            "Risiko Tinggi": COLORS["crimson"],
            "Risiko Sedang": COLORS["amber"],
            "Risiko Rendah": COLORS["teal"],
        }
        cat_order = {"risk_tier": ["Risiko Rendah", "Risiko Sedang", "Risiko Tinggi"]}
    else:
        color_col = "stroke_label"
        color_map = {
            "Non-Stroke": COLORS["slate_line"],
            "Stroke": COLORS["crimson"],
        }
        cat_order = {"stroke_label": ["Non-Stroke", "Stroke"]}

    fig_map = px.scatter(
        map_df,
        x="age",
        y="avg_glucose_level",
        color=color_col,
        size="bmi",
        size_max=14,
        opacity=0.72,
        color_discrete_map=color_map,
        category_orders=cat_order,
        custom_data=["patient_id", "stroke_label", "stroke_prob", "bmi"],
        labels={
            "age": "Usia Pasien (tahun)",
            "avg_glucose_level": "Rata-rata Kadar Glukosa (mg/dL)",
            "risk_tier": "Kategori Risiko",
            "stroke_label": "Status Aktual",
        },
    )
    fig_map.update_traces(
        hovertemplate=(
            "<b>Pasien #%{customdata[0]}</b><br>"
            "Usia: %{x:.1f} thn<br>"
            "Glukosa: %{y:.1f} mg/dL<br>"
            "BMI: %{customdata[3]:.1f}<br>"
            "Probabilitas Risiko: %{customdata[2]:.1%}<br>"
            "Riwayat Aktual: %{customdata[1]}<extra></extra>"
        ),
        marker=dict(line=dict(width=0.4, color="#FFFFFF")),
    )
    fig_map.add_vline(
        x=pop_means["age"],
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Rata-rata Usia ({pop_means['age']:.1f})",
        annotation_position="top right",
        annotation_font_color="#64748B",
    )
    fig_map.add_hline(
        y=pop_means["avg_glucose_level"],
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Rata-rata Glukosa ({pop_means['avg_glucose_level']:.1f})",
        annotation_position="bottom right",
        annotation_font_color="#64748B",
    )
    apply_editorial_layout(fig_map, height=430, legend_top=True)
    st.plotly_chart(fig_map, use_container_width=True)

    st.markdown("<div style='height:0.35rem;'></div>", unsafe_allow_html=True)
    sel_col1, sel_col2 = st.columns([1.2, 2.2])
    with sel_col1:
        filter_tier_insp = st.selectbox(
            "Filter Kelompok Pasien di Inspektor:",
            ["Semua Pasien", "Risiko Tinggi", "Risiko Sedang", "Risiko Rendah", "Kasus Stroke Aktual"],
        )

    if filter_tier_insp == "Kasus Stroke Aktual":
        pool_df = df_enriched[df_enriched["stroke"] == 1].sort_values("stroke_prob", ascending=False)
    elif filter_tier_insp in ["Risiko Tinggi", "Risiko Sedang", "Risiko Rendah"]:
        pool_df = df_enriched[df_enriched["risk_tier"] == filter_tier_insp].sort_values("stroke_prob", ascending=False)
    else:
        pool_df = df_enriched.sort_values("stroke_prob", ascending=False)

    sample_ids = pool_df["patient_id"].head(250).tolist()
    id_to_label = {
        int(r["patient_id"]): (
            f"Pasien #{int(r['patient_id'])} — {r['gender']}, {r['age']:.0f} thn | "
            f"P(Stroke) {r['stroke_prob']*100:.1f}% ({r['stroke_label']})"
        )
        for _, r in pool_df.head(250).iterrows()
    }

    with sel_col2:
        selected_pid = st.selectbox(
            "Pilih Pasien untuk Inspeksi Profil Lengkap:",
            options=sample_ids,
            format_func=lambda pid: id_to_label[int(pid)],
        )

    p_row = df_enriched[df_enriched["patient_id"] == selected_pid].iloc[0]
    p_tier = p_row["risk_tier"]
    badge_cls = "badge-high" if p_tier == "Risiko Tinggi" else ("badge-mid" if p_tier == "Risiko Sedang" else "badge-low")

    risk_drivers = []
    if p_row["age"] >= 60:
        risk_drivers.append(f"usia lanjut ({p_row['age']:.0f} tahun)")
    if p_row["hypertension"] == 1:
        risk_drivers.append("riwayat hipertensi")
    if p_row["heart_disease"] == 1:
        risk_drivers.append("riwayat penyakit jantung")
    if p_row["avg_glucose_level"] >= 140:
        risk_drivers.append(f"kadar glukosa tinggi ({p_row['avg_glucose_level']:.1f} mg/dL)")
    if p_row["smoking_status"] in ["smokes", "formerly smoked"]:
        risk_drivers.append("riwayat merokok")

    if risk_drivers:
        rekomendasi_txt = (
            f"Faktor pemicu utama terdeteksi: {', '.join(risk_drivers)}. "
            + (
                "Disarankan prioritas skrining kardiovaskular dan pemantauan klinis berkala."
                if p_tier == "Risiko Tinggi"
                else "Disarankan pemantauan faktor metabolik dan pengendalian gaya hidup."
            )
        )
    else:
        rekomendasi_txt = (
            "Tidak ditemukan faktor risiko klinis mayor (usia relatif muda tanpa komorbiditas utama). "
            "Pertahankan pola hidup sehat dan pemeriksaan rutin."
        )

    st.markdown(
        f"""
        <div class="panel-card">
            <div class="inspector-header">
                <div>
                    <div class="section-kicker">INSPEKTOR PASIEN TERPILIH</div>
                    <h2 class="inspector-name">Pasien #{int(p_row['patient_id'])} &middot; {p_row['gender']}, {p_row['age']:.0f} Tahun</h2>
                </div>
                <div style="display:flex; gap:0.45rem; flex-wrap:wrap; align-items:center;">
                    <span class="badge {badge_cls}">&#9679; {p_tier} ({p_row['stroke_prob']*100:.1f}%)</span>
                    <span class="badge badge-neutral">Aktual: {p_row['stroke_label']}</span>
                </div>
            </div>
            <div style="font-size:0.9rem; color:#334155; line-height:1.55;">
                <strong>Ringkasan Klinis:</strong> {rekomendasi_txt}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    insp_left, insp_right = st.columns([1.35, 1.0])
    with insp_left:
        st.markdown(
            '<div class="section-kicker">PROFIL 6 INDIKATOR VS RATA-RATA POPULASI</div>'
            '<div class="section-title">Perbandingan Indikator Pasien</div>',
            unsafe_allow_html=True,
        )

        d_age = p_row["age"] - pop_means["age"]
        d_glu = p_row["avg_glucose_level"] - pop_means["avg_glucose_level"]
        d_bmi = p_row["bmi"] - pop_means["bmi"]
        d_prob = (p_row["stroke_prob"] - pop_means["stroke_prob"]) * 100

        def delta_badge(val: float, suffix: str, higher_is_worse: bool = True) -> str:
            arrow = "&uarr;" if val >= 0 else "&darr;"
            sign = "+" if val >= 0 else ""
            if abs(val) < 0.05:
                cls = "delta-neutral"
            elif (val > 0 and higher_is_worse) or (val < 0 and not higher_is_worse):
                cls = "delta-bad"
            else:
                cls = "delta-good"
            return f'<span class="delta-pill {cls}">{arrow} {sign}{val:.1f}{suffix} vs populasi</span>'

        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown(
                f"""
                <div class="ind-tile">
                    <div class="ind-label">Usia (Tahun)</div>
                    <div class="ind-val">{p_row['age']:.1f}</div>
                    {delta_badge(d_age, " thn", True)}
                </div>
                <div class="ind-tile">
                    <div class="ind-label">Riwayat Hipertensi</div>
                    <div class="ind-val">{"Ya" if p_row['hypertension']==1 else "Tidak"}</div>
                    <span class="delta-pill {'delta-bad' if p_row['hypertension']==1 else 'delta-good'}">
                        {"Risiko 3.3x lebih tinggi" if p_row['hypertension']==1 else "Baseline (9.7% populasi)"}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                f"""
                <div class="ind-tile">
                    <div class="ind-label">Kadar Glukosa (mg/dL)</div>
                    <div class="ind-val">{p_row['avg_glucose_level']:.1f}</div>
                    {delta_badge(d_glu, " mg/dL", True)}
                </div>
                <div class="ind-tile">
                    <div class="ind-label">Penyakit Jantung</div>
                    <div class="ind-val">{"Ya" if p_row['heart_disease']==1 else "Tidak"}</div>
                    <span class="delta-pill {'delta-bad' if p_row['heart_disease']==1 else 'delta-good'}">
                        {"Risiko 4.1x lebih tinggi" if p_row['heart_disease']==1 else "Baseline (5.4% populasi)"}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                f"""
                <div class="ind-tile">
                    <div class="ind-label">Body Mass Index (BMI)</div>
                    <div class="ind-val">{p_row['bmi']:.1f}</div>
                    {delta_badge(d_bmi, "", True)}
                </div>
                <div class="ind-tile">
                    <div class="ind-label">Probabilitas Model</div>
                    <div class="ind-val" style="color:{COLORS['crimson'] if p_row['stroke_prob']>=0.5 else COLORS['teal']};">{p_row['stroke_prob']*100:.1f}%</div>
                    {delta_badge(d_prob, "%", True)}
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.caption(
            f"Profil Gaya Hidup & Demografi: Status Menikah = **{p_row['ever_married']}** · "
            f"Pekerjaan = **{p_row['work_type']}** · Tempat Tinggal = **{p_row['Residence_type']}** · "
            f"Merokok = **{p_row['smoking_status']}**"
        )

    with insp_right:
        st.markdown(
            '<div class="section-kicker">RADAR PROFIL (SKALA 0–100)</div>'
            '<div class="section-title">Posisi Relatif Pasien</div>',
            unsafe_allow_html=True,
        )
        p_radar = compute_radar_scores(p_row.to_dict(), df_enriched)
        stroke_radar = compute_radar_scores(stroke_means, df_enriched)
        pop_radar = compute_radar_scores(pop_means, df_enriched)

        fig_radar_p = make_radar_chart(
            [
                (f"Pasien #{int(p_row['patient_id'])}", p_radar, COLORS["crimson"], "solid", True),
                ("Rata-rata Stroke", stroke_radar, COLORS["amber"], "dash", False),
                ("Rata-rata Populasi", pop_radar, COLORS["ink_subtle"], "dot", False),
            ],
            height=355,
        )
        st.plotly_chart(fig_radar_p, use_container_width=True)


# ==========================================
# TAB 2: EKSPLORASI POPULASI (EDA)
# ==========================================
with tab_eda:
    st.markdown(
        '<div class="section-kicker">02 / FILTER POPULASI INTERAKTIF</div>'
        '<div class="section-title">Eksplorasi Karakteristik Klinis &amp; Gaya Hidup</div>',
        unsafe_allow_html=True,
    )

    f1, f2, f3, f4 = st.columns([1.1, 1.1, 1.4, 1.4])
    with f1:
        f_status = st.multiselect(
            "Status Stroke:",
            options=["Non-Stroke", "Stroke"],
            default=["Non-Stroke", "Stroke"],
        )
    with f2:
        f_gender = st.multiselect(
            "Jenis Kelamin:",
            options=["Female", "Male"],
            default=["Female", "Male"],
        )
    with f3:
        f_age = st.slider(
            "Rentang Usia (tahun):",
            min_value=0,
            max_value=82,
            value=(0, 82),
        )
    with f4:
        f_glu = st.slider(
            "Rentang Kadar Glukosa (mg/dL):",
            min_value=55,
            max_value=275,
            value=(55, 275),
        )

    df_eda = df_enriched[
        (df_enriched["stroke_label"].isin(f_status))
        & (df_enriched["gender"].isin(f_gender))
        & (df_enriched["age"] >= f_age[0])
        & (df_enriched["age"] <= f_age[1])
        & (df_enriched["avg_glucose_level"] >= f_glu[0])
        & (df_enriched["avg_glucose_level"] <= f_glu[1])
    ].copy()

    if len(df_eda) == 0:
        st.warning("Tidak ada pasien yang memenuhi kombinasi filter di atas. Silakan perlebar rentang filter.")
    else:
        st.caption(
            f"Menampilkan **{len(df_eda):,} pasien** ({len(df_eda)/len(df_enriched)*100:.1f}% populasi) · "
            f"Kasus Stroke: **{int(df_eda['stroke'].sum())}** ({df_eda['stroke'].mean()*100:.2f}%)"
        )

        eda_r1_left, eda_r1_right = st.columns([1.0, 1.45])
        with eda_r1_left:
            st.markdown(
                '<div class="section-kicker">PROFIL KOMPARATIF</div>'
                '<div class="section-title">Radar Profil: Stroke vs Non-Stroke</div>',
                unsafe_allow_html=True,
            )
            r_stroke_f = compute_radar_scores(
                {k: float(df_eda[df_eda["stroke"] == 1][k].mean()) for k in pop_means}
                if (df_eda["stroke"] == 1).any()
                else stroke_means,
                df_enriched,
            )
            r_nonstroke_f = compute_radar_scores(
                {k: float(df_eda[df_eda["stroke"] == 0][k].mean()) for k in pop_means}
                if (df_eda["stroke"] == 0).any()
                else nonstroke_means,
                df_enriched,
            )
            fig_radar_grp = make_radar_chart(
                [
                    ("Kelompok Stroke", r_stroke_f, COLORS["crimson"], "solid", True),
                    ("Kelompok Non-Stroke", r_nonstroke_f, COLORS["teal"], "solid", True),
                ],
                height=395,
            )
            st.plotly_chart(fig_radar_grp, use_container_width=True)

        with eda_r1_right:
            st.markdown(
                '<div class="section-kicker">ANALISIS BIVARIAT</div>'
                '<div class="section-title">Interactive Bubble Scatter Plot</div>',
                unsafe_allow_html=True,
            )
            axis_options = {
                "age": "Usia (tahun)",
                "avg_glucose_level": "Kadar Glukosa (mg/dL)",
                "bmi": "Body Mass Index (BMI)",
                "stroke_prob": "Probabilitas Risiko Model",
            }
            sc1, sc2, sc3 = st.columns(3)
            x_var = sc1.selectbox("Sumbu X:", list(axis_options.keys()), index=0, format_func=lambda k: axis_options[k])
            y_var = sc2.selectbox("Sumbu Y:", list(axis_options.keys()), index=1, format_func=lambda k: axis_options[k])
            size_var = sc3.selectbox("Ukuran Bubble:", list(axis_options.keys()), index=2, format_func=lambda k: axis_options[k])

            eda_stroke_part = df_eda[df_eda["stroke"] == 1]
            eda_non_part = df_eda[df_eda["stroke"] == 0]
            if len(eda_non_part) > 1200:
                eda_non_part = eda_non_part.sample(1200, random_state=42)
            scatter_df = pd.concat([eda_non_part, eda_stroke_part], ignore_index=True)

            fig_scat = px.scatter(
                scatter_df,
                x=x_var,
                y=y_var,
                size=size_var,
                size_max=15,
                color="stroke_label",
                opacity=0.68,
                color_discrete_map={"Non-Stroke": COLORS["teal"], "Stroke": COLORS["crimson"]},
                category_orders={"stroke_label": ["Non-Stroke", "Stroke"]},
                labels={x_var: axis_options[x_var], y_var: axis_options[y_var], "stroke_label": "Status"},
                hover_data={"patient_id": True, "age": ":.1f", "avg_glucose_level": ":.1f", "bmi": ":.1f"},
            )
            apply_editorial_layout(fig_scat, height=345, legend_top=True)
            st.plotly_chart(fig_scat, use_container_width=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        eda_r2_left, eda_r2_right = st.columns(2)
        with eda_r2_left:
            st.markdown(
                '<div class="section-kicker">DISTRIBUSI NUMERIK</div>'
                '<div class="section-title">Sebaran Indikator per Status Stroke</div>',
                unsafe_allow_html=True,
            )
            box_var = st.selectbox(
                "Pilih Indikator untuk Boxplot:",
                ["age", "avg_glucose_level", "bmi", "stroke_prob"],
                format_func=lambda k: axis_options[k],
            )
            box_sample_non = (
                eda_non_part.sample(min(450, len(eda_non_part)), random_state=42)
                if len(eda_non_part) > 0
                else eda_non_part
            )
            box_df = pd.concat([box_sample_non, eda_stroke_part], ignore_index=True)

            fig_box = px.box(
                box_df,
                x="stroke_label",
                y=box_var,
                color="stroke_label",
                points="all",
                color_discrete_map={"Non-Stroke": COLORS["teal"], "Stroke": COLORS["crimson"]},
                category_orders={"stroke_label": ["Non-Stroke", "Stroke"]},
                labels={"stroke_label": "", box_var: axis_options[box_var]},
            )
            fig_box.update_traces(jitter=0.35, pointpos=-1.65, marker=dict(size=4.5, opacity=0.5))
            apply_editorial_layout(fig_box, height=380, legend_top=False)
            fig_box.update_layout(showlegend=False)
            st.plotly_chart(fig_box, use_container_width=True)

        with eda_r2_right:
            st.markdown(
                '<div class="section-kicker">PREVALENSI KATEGORIK</div>'
                '<div class="section-title">Persentase Kejadian Stroke per Kelompok</div>',
                unsafe_allow_html=True,
            )
            cat_choice_map = {
                "age_group": "Kelompok Usia",
                "hypertension": "Riwayat Hipertensi (0 = Tidak, 1 = Ya)",
                "heart_disease": "Penyakit Jantung (0 = Tidak, 1 = Ya)",
                "work_type": "Jenis Pekerjaan",
                "smoking_status": "Status Merokok",
                "ever_married": "Status Pernikahan",
                "gender": "Jenis Kelamin",
                "Residence_type": "Tipe Tempat Tinggal",
            }
            chosen_cat = st.selectbox(
                "Pilih Faktor Klinis / Gaya Hidup:",
                list(cat_choice_map.keys()),
                format_func=lambda k: cat_choice_map[k],
            )
            prev_df = (
                df_eda.groupby(chosen_cat, observed=False)["stroke"]
                .agg(["count", "mean"])
                .reset_index()
            )
            prev_df["pct"] = prev_df["mean"] * 100
            prev_df["label_str"] = prev_df[chosen_cat].astype(str)
            if chosen_cat in ["hypertension", "heart_disease"]:
                prev_df["label_str"] = prev_df[chosen_cat].map({0: "Tidak", 1: "Ya"})
            prev_df = prev_df.sort_values("pct", ascending=True)

            max_pct = float(prev_df["pct"].max())
            bar_colors = [
                COLORS["crimson"] if v >= max_pct - 1e-6 else "#CBD5E1"
                for v in prev_df["pct"]
            ]

            fig_prev = go.Figure(
                go.Bar(
                    x=prev_df["pct"],
                    y=prev_df["label_str"],
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{p:.2f}% (n={n:,})" for p, n in zip(prev_df["pct"], prev_df["count"])],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Prevalensi Stroke: %{x:.2f}%<extra></extra>",
                )
            )
            apply_editorial_layout(fig_prev, height=380, legend_top=False)
            fig_prev.update_layout(
                xaxis_title="Persentase Stroke (%)",
                yaxis_title="",
                xaxis_range=[0, max(max_pct * 1.32, 6.0)],
            )
            st.plotly_chart(fig_prev, use_container_width=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)

        eda_r3_left, eda_r3_right = st.columns([1.25, 1.0])
        with eda_r3_left:
            st.markdown(
                '<div class="section-kicker">EKSPLORASI MULTIVARIAT</div>'
                '<div class="section-title">Visualisasi 3D Ruang Klinis (Usia, Glukosa, BMI)</div>',
                unsafe_allow_html=True,
            )
            vis3d_non = (
                eda_non_part.sample(min(600, len(eda_non_part)), random_state=42)
                if len(eda_non_part) > 0
                else eda_non_part
            )
            vis3d_df = pd.concat([vis3d_non, eda_stroke_part], ignore_index=True)

            fig_3d = px.scatter_3d(
                vis3d_df,
                x="age",
                y="avg_glucose_level",
                z="bmi",
                color="stroke_label",
                opacity=0.72,
                color_discrete_map={"Non-Stroke": COLORS["teal"], "Stroke": COLORS["crimson"]},
                category_orders={"stroke_label": ["Non-Stroke", "Stroke"]},
                labels={
                    "age": "Usia",
                    "avg_glucose_level": "Glukosa",
                    "bmi": "BMI",
                    "stroke_label": "Status",
                },
            )
            fig_3d.update_traces(marker=dict(size=4))
            fig_3d.update_layout(
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=0, r=0, t=30, b=0),
                font=dict(family="Inter, sans-serif", size=11.5, color="#334155"),
                legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0),
                scene=dict(
                    bgcolor="#FFFFFF",
                    xaxis=dict(gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
                    yaxis=dict(gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
                    zaxis=dict(gridcolor="#E2E8F0", backgroundcolor="#F8FAFC"),
                ),
            )
            st.plotly_chart(fig_3d, use_container_width=True)

        with eda_r3_right:
            st.markdown(
                '<div class="section-kicker">UJI MULTIKOLINEARITAS</div>'
                '<div class="section-title">Matriks Korelasi Antarvariabel</div>',
                unsafe_allow_html=True,
            )
            corr_cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
            corr_labels = ["Usia", "Glukosa", "BMI", "Hipertensi", "Jantung", "Stroke"]
            corr_mat = df_eda[corr_cols].corr().round(2)

            fig_hm = go.Figure(
                go.Heatmap(
                    z=corr_mat.values,
                    x=corr_labels,
                    y=corr_labels,
                    colorscale=[
                        [0.0, "#0F766E"],
                        [0.5, "#F8FAFC"],
                        [1.0, "#D63B4C"],
                    ],
                    zmin=-0.5,
                    zmax=1.0,
                    text=corr_mat.values,
                    texttemplate="%{text:.2f}",
                    textfont=dict(size=11.5),
                    hovertemplate="%{y} vs %{x}: <b>%{z:.2f}</b><extra></extra>",
                )
            )
            apply_editorial_layout(fig_hm, height=420, legend_top=False)
            fig_hm.update_layout(yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_hm, use_container_width=True)


# ==========================================
# TAB 3: EVALUASI & PERBANDINGAN MODEL
# ==========================================
with tab_eval:
    st.markdown(
        '<div class="section-kicker">03 / BENCHMARK PEMODELAN</div>'
        '<div class="section-title">Perbandingan Performa Logistic Regression, Random Forest, dan XGBoost</div>',
        unsafe_allow_html=True,
    )

    stage_choice = st.radio(
        "Tahap Evaluasi:",
        ["Data Uji 20% (Setelah Tuning F2-Score)", "Baseline 5-Fold CV (Parameter Default)"],
        horizontal=True,
    )

    if stage_choice == "Data Uji 20% (Setelah Tuning F2-Score)":
        active_df = TEST_EVAL_BENCHMARK_DF
        metrics_to_plot = ["Recall", "Precision", "F1-Score", "ROC-AUC"]
        st.dataframe(active_df.style.format("{:.3f}").highlight_max(axis=0, color="#E0F2FE"), use_container_width=True)
        st.caption(
            "Model terbaik adalah **Logistic Regression** (C = 0.01) dengan ROC-AUC tertinggi (**0.840**) "
            "dan Recall tinggi (**0.800**, mendeteksi 40 dari 50 pasien stroke di data uji) serta Precision lebih stabil daripada Random Forest."
        )
    else:
        active_df = CV_BASELINE_DF
        metrics_to_plot = ["Recall", "Precision", "F1-Score", "ROC-AUC"]
        st.dataframe(active_df.style.format("{:.3f}").highlight_max(axis=0, color="#E0F2FE"), use_container_width=True)
        st.caption(
            "Pada parameter default, Random Forest (Recall 0.106) dan XGBoost (Recall 0.136) mengalami overfitting "
            "pada data latih. Optimasi GridSearchCV berbasis **F2-score** menaikkan Recall keduanya secara drastis ke 0.700–0.820."
        )

    with st.expander("Lihat Konfigurasi Hyperparameter Terbaik Hasil GridSearchCV (F2-Score)"):
        st.dataframe(TUNING_SUMMARY_DF, use_container_width=True)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    ev_r1_left, ev_r1_right = st.columns(2)
    with ev_r1_left:
        st.markdown(
            '<div class="section-kicker">KOMPARASI METRIK</div>'
            '<div class="section-title">Grouped Bar Chart Kinerja Model</div>',
            unsafe_allow_html=True,
        )
        metric_palette = {
            "Recall": COLORS["crimson"],
            "Precision": COLORS["amber"],
            "F1-Score": COLORS["slate_line"],
            "ROC-AUC": COLORS["primary"],
        }
        fig_grp = go.Figure()
        for m in metrics_to_plot:
            fig_grp.add_trace(
                go.Bar(
                    name=m,
                    x=active_df.index.tolist(),
                    y=active_df[m].tolist(),
                    marker_color=metric_palette[m],
                    text=[f"{v:.2f}" for v in active_df[m]],
                    textposition="outside",
                )
            )
        apply_editorial_layout(fig_grp, height=390, legend_top=True)
        fig_grp.update_layout(barmode="group", yaxis_range=[0, 1.08], yaxis_title="Skor")
        st.plotly_chart(fig_grp, use_container_width=True)

    with ev_r1_right:
        st.markdown(
            '<div class="section-kicker">KEMAMPUAN DISKRIMINASI</div>'
            '<div class="section-title">Kurva ROC Komparatif pada Data Uji</div>',
            unsafe_allow_html=True,
        )
        roc_colors = {
            "Logistic Regression": COLORS["crimson"],
            "XGBoost": COLORS["primary"],
            "Random Forest": COLORS["amber"],
        }
        fig_roc = go.Figure()
        fig_roc.add_vrect(
            x0=0,
            x1=0.2,
            fillcolor="rgba(15, 76, 92, 0.06)",
            line_width=0,
            annotation_text="Zona FPR Rendah (<0.2)",
            annotation_position="top left",
            annotation_font_size=10,
            annotation_font_color="#0F4C5C",
        )
        for m_name, m_pipe in models_dict.items():
            probs_m = m_pipe.predict_proba(X_test)[:, 1]
            fpr_m, tpr_m, _ = roc_curve(y_test, probs_m)
            auc_m = roc_auc_score(y_test, probs_m)
            fig_roc.add_trace(
                go.Scatter(
                    x=fpr_m,
                    y=tpr_m,
                    mode="lines",
                    name=f"{m_name} (AUC = {auc_m:.3f})",
                    line=dict(
                        color=roc_colors.get(m_name, COLORS["teal"]),
                        width=3.0 if m_name == "Logistic Regression" else 2.0,
                    ),
                    hovertemplate="FPR: %{x:.2f}<br>Recall (TPR): %{y:.2f}<extra>" + m_name + "</extra>",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Baseline Acak (0.500)",
                line=dict(color="#94A3B8", width=1.4, dash="dash"),
            )
        )
        apply_editorial_layout(fig_roc, height=390, legend_top=True)
        fig_roc.update_layout(
            xaxis_title="False Positive Rate (FPR)",
            yaxis_title="True Positive Rate (Recall)",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1.03],
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    ev_r2_left, ev_r2_right = st.columns([1.0, 1.25])
    with ev_r2_left:
        st.markdown(
            '<div class="section-kicker">DETAIL KESALAHAN KLASIFIKASI</div>'
            '<div class="section-title">Confusion Matrix Data Uji (n = 1.022)</div>',
            unsafe_allow_html=True,
        )
        cm_model_name = st.selectbox("Pilih Model untuk Confusion Matrix:", list(models_dict.keys()))
        sel_pipe = models_dict[cm_model_name]
        y_pred_cm = sel_pipe.predict(X_test)
        cm = confusion_matrix(y_test, y_pred_cm)
        tn, fp, fn, tp = cm.ravel()

        fig_cm = go.Figure(
            go.Heatmap(
                z=cm,
                x=["Prediksi: Non-Stroke", "Prediksi: Stroke"],
                y=["Aktual: Non-Stroke", "Aktual: Stroke"],
                colorscale=[[0, "#F8FAFC"], [0.5, "#BAE6FD"], [1.0, "#0F4C5C"]],
                text=[
                    [f"{tn}<br>(True Negative)", f"{fp}<br>(False Positive)"],
                    [f"{fn}<br>(False Negative)", f"{tp}<br>(True Positive)"],
                ],
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=12.5),
                showscale=False,
                hovertemplate="%{y} | %{x}: <b>%{z} pasien</b><extra></extra>",
            )
        )
        apply_editorial_layout(fig_cm, height=340, legend_top=False)
        fig_cm.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            f"**{cm_model_name}:** Berhasil mendeteksi **{tp} dari {tp+fn} pasien stroke** "
            f"(Recall {tp/(tp+fn)*100:.1f}%), dengan {fn} kasus terlewat dan {fp} alarm palsu."
        )

    with ev_r2_right:
        st.markdown(
            '<div class="section-kicker">INTERPRETABILITAS FITUR</div>'
            '<div class="section-title">Faktor Risiko Paling Berpengaruh</div>',
            unsafe_allow_html=True,
        )
        feat_view = st.radio(
            "Metode Interpretasi:",
            ["Koefisien Logistic Regression (Terstandarisasi)", "Mutual Information (Data Latih)"],
            horizontal=True,
        )

        if feat_view.startswith("Koefisien"):
            lr_step = lr_model.named_steps["model"]
            koef_s = pd.Series(lr_step.coef_[0], index=feature_cols).sort_values()
            pretty_idx = [FEATURE_LABELS_ID.get(c, c) for c in koef_s.index]
            c_bars = [COLORS["crimson"] if v > 0 else COLORS["teal"] for v in koef_s.values]

            fig_fi = go.Figure(
                go.Bar(
                    x=koef_s.values,
                    y=pretty_idx,
                    orientation="h",
                    marker_color=c_bars,
                    text=[f"{v:+.2f}" for v in koef_s.values],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Koefisien: %{x:+.3f}<extra></extra>",
                )
            )
            fig_fi.add_vline(x=0, line_color="#334155", line_width=1.2)
            apply_editorial_layout(fig_fi, height=390, legend_top=False)
            fig_fi.update_layout(
                xaxis_title="Koefisien (Merah = Menaikkan Risiko, Teal = Menurunkan)",
                yaxis_title="",
                xaxis_range=[min(float(koef_s.min()) * 1.4, -0.35), float(koef_s.max()) * 1.18],
            )
            st.plotly_chart(fig_fi, use_container_width=True)
        else:
            mi_pretty = [FEATURE_LABELS_ID.get(c, c) for c in mi_scores.index]
            mi_max = float(mi_scores.max())
            mi_colors = [COLORS["crimson"] if v >= mi_max * 0.8 else "#94A3B8" for v in mi_scores.values]

            fig_mi = go.Figure(
                go.Bar(
                    x=mi_scores.values,
                    y=mi_pretty,
                    orientation="h",
                    marker_color=mi_colors,
                    text=[f"{v:.4f}" for v in mi_scores.values],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Mutual Information: %{x:.4f}<extra></extra>",
                )
            )
            apply_editorial_layout(fig_mi, height=390, legend_top=False)
            fig_mi.update_layout(
                xaxis_title="Skor Mutual Information",
                yaxis_title="",
                xaxis_range=[0, mi_max * 1.22],
            )
            st.plotly_chart(fig_mi, use_container_width=True)


# ==========================================
# TAB 4: SIMULATOR PREDIKSI RISIKO STROKE
# ==========================================
with tab_sim:
    st.markdown(
        '<div class="section-kicker">04 / SIMULASI SKRINING REAL-TIME</div>'
        '<div class="section-title">Simulator Prediksi Risiko Stroke Pasien Baru</div>'
        '<div class="section-desc">Sesuaikan indikator klinis di bawah atau pilih salah satu profil preset '
        'untuk melihat perubahan probabilitas risiko dan kontribusi setiap fitur secara langsung.</div>',
        unsafe_allow_html=True,
    )

    PRESETS = {
        "high": dict(
            age=74.0,
            avg_glucose_level=218.0,
            bmi=31.4,
            hypertension="Ya",
            heart_disease="Ya",
            gender="Male",
            ever_married="Yes",
            work_type="Self-employed",
            residence_type="Urban",
            smoking_status="formerly smoked",
        ),
        "mid": dict(
            age=56.0,
            avg_glucose_level=132.0,
            bmi=29.5,
            hypertension="Ya",
            heart_disease="Tidak",
            gender="Female",
            ever_married="Yes",
            work_type="Private",
            residence_type="Urban",
            smoking_status="smokes",
        ),
        "low": dict(
            age=28.0,
            avg_glucose_level=86.0,
            bmi=22.4,
            hypertension="Tidak",
            heart_disease="Tidak",
            gender="Female",
            ever_married="No",
            work_type="Private",
            residence_type="Rural",
            smoking_status="never smoked",
        ),
    }

    if "sim_age" not in st.session_state:
        for k, v in PRESETS["mid"].items():
            st.session_state[f"sim_{k}"] = v

    def apply_preset(key: str):
        for k, v in PRESETS[key].items():
            st.session_state[f"sim_{k}"] = v

    pb1, pb2, pb3 = st.columns(3)
    with pb1:
        st.button(
            "Preset 1: Lansia + Komorbid (Risiko Tinggi)",
            use_container_width=True,
            on_click=apply_preset,
            args=("high",),
        )
    with pb2:
        st.button(
            "Preset 2: Pra-Lansia + Hipertensi (Menengah)",
            use_container_width=True,
            on_click=apply_preset,
            args=("mid",),
        )
    with pb3:
        st.button(
            "Preset 3: Dewasa Muda Sehat (Risiko Rendah)",
            use_container_width=True,
            on_click=apply_preset,
            args=("low",),
        )

    st.markdown("<div style='height:0.4rem;'></div>", unsafe_allow_html=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_age = st.slider("Usia (tahun)", 1.0, 90.0, step=1.0, key="sim_age")
        sim_hypertension = st.selectbox("Riwayat Hipertensi", ["Tidak", "Ya"], key="sim_hypertension")
        sim_gender = st.selectbox(
            "Jenis Kelamin",
            ["Male", "Female"],
            format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan",
            key="sim_gender",
        )
    with s2:
        sim_glucose = st.slider("Rata-rata Kadar Glukosa (mg/dL)", 50.0, 300.0, step=1.0, key="sim_avg_glucose_level")
        sim_heart = st.selectbox("Riwayat Penyakit Jantung", ["Tidak", "Ya"], key="sim_heart_disease")
        sim_married = st.selectbox(
            "Pernah Menikah?",
            ["Yes", "No"],
            format_func=lambda x: "Ya" if x == "Yes" else "Tidak",
            key="sim_ever_married",
        )
    with s3:
        sim_bmi = st.slider("Body Mass Index (BMI)", 12.0, 60.0, step=0.1, key="sim_bmi")
        sim_smoking = st.selectbox(
            "Status Merokok",
            ["never smoked", "formerly smoked", "smokes", "Unknown"],
            format_func=lambda x: {
                "never smoked": "Tidak Pernah Merokok",
                "formerly smoked": "Mantan Perokok",
                "smokes": "Perokok Aktif",
                "Unknown": "Tidak Diketahui",
            }[x],
            key="sim_smoking_status",
        )
        sim_work = st.selectbox(
            "Jenis Pekerjaan",
            ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
            format_func=lambda x: {
                "Private": "Swasta",
                "Self-employed": "Wiraswasta",
                "Govt_job": "PNS / Pemerintahan",
                "children": "Anak-anak",
                "Never_worked": "Belum Bekerja",
            }[x],
            key="sim_work_type",
        )

    adv1, adv2, adv3 = st.columns([1, 1, 1])
    with adv1:
        sim_residence = st.selectbox(
            "Tipe Tempat Tinggal",
            ["Urban", "Rural"],
            format_func=lambda x: "Perkotaan (Urban)" if x == "Urban" else "Pedesaan (Rural)",
            key="sim_residence_type",
        )
    with adv2:
        sim_threshold = st.slider(
            "Ambang Batas Klasifikasi (Threshold)",
            min_value=0.15,
            max_value=0.85,
            value=0.50,
            step=0.05,
            help="Default model 0.50. Menurunkan threshold membuat skrining lebih sensitif (Recall naik).",
        )
    with adv3:
        with st.expander("Kalkulator BMI Cepat"):
            kb_w = st.number_input("Berat (kg)", 20.0, 200.0, 68.0, 0.5)
            kb_h = st.number_input("Tinggi (cm)", 80.0, 220.0, 168.0, 1.0)
            st.caption(f"BMI terhitung: **{kb_w / ((kb_h/100)**2):.1f}**")

    X_sim = build_input_row(
        age=sim_age,
        hypertension=1 if sim_hypertension == "Ya" else 0,
        heart_disease=1 if sim_heart == "Ya" else 0,
        avg_glucose_level=sim_glucose,
        bmi=sim_bmi,
        gender=sim_gender,
        ever_married=sim_married,
        work_type=sim_work,
        residence_type=sim_residence,
        smoking_status=sim_smoking,
        feature_cols=feature_cols,
    )
    prob_sim = float(lr_model.predict_proba(X_sim)[0, 1])
    is_high = prob_sim >= sim_threshold

    if is_high:
        sim_tier_label = "BERISIKO TINGGI STROKE"
        sim_badge_cls = "badge-high"
        gauge_bar_color = COLORS["crimson"]
        sim_note = (
            f"Probabilitas prediksi ({prob_sim*100:.1f}%) melampaui ambang batas skrining ({sim_threshold*100:.0f}%). "
            "Profil ini memiliki kemiripan kuat dengan pola kasus stroke pada data latih; dianjurkan evaluasi medis lanjutan."
        )
    elif prob_sim >= sim_threshold * 0.5:
        sim_tier_label = "BERISIKO MENENGAH (WASPADA)"
        sim_badge_cls = "badge-mid"
        gauge_bar_color = COLORS["amber"]
        sim_note = (
            f"Probabilitas prediksi ({prob_sim*100:.1f}%) masih di bawah ambang batas tinggi ({sim_threshold*100:.0f}%), "
            "namun mulai menunjukkan beberapa faktor risiko yang perlu dikendalikan secara berkala."
        )
    else:
        sim_tier_label = "BERISIKO RENDAH STROKE"
        sim_badge_cls = "badge-low"
        gauge_bar_color = COLORS["teal"]
        sim_note = (
            f"Probabilitas prediksi ({prob_sim*100:.1f}%) berada jauh di bawah ambang batas skrining ({sim_threshold*100:.0f}%). "
            "Pertahankan tekanan darah, glukosa darah, dan aktivitas fisik yang sehat."
        )

    st.markdown("---")
    res_left, res_right = st.columns([1.0, 1.35])

    with res_left:
        st.markdown(
            f"""
            <div style="margin-bottom:0.5rem;">
                <div class="section-kicker">HASIL PREDIKSI REAL-TIME</div>
                <span class="badge {sim_badge_cls}">&#9679; {sim_tier_label}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=prob_sim * 100,
                number={
                    "suffix": "%",
                    "valueformat": ".1f",
                    "font": {"family": "JetBrains Mono", "size": 38, "color": "#0F172A"},
                },
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#94A3B8"},
                    "bar": {"color": gauge_bar_color, "thickness": 0.34},
                    "bgcolor": "#FFFFFF",
                    "borderwidth": 1,
                    "bordercolor": "#E2E8F0",
                    "steps": [
                        {"range": [0, 25], "color": "#F0FDFA"},
                        {"range": [25, 50], "color": "#FFFBEB"},
                        {"range": [50, 100], "color": "#FEF2F2"},
                    ],
                    "threshold": {
                        "line": {"color": "#0F172A", "width": 3},
                        "thickness": 0.78,
                        "value": sim_threshold * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            height=255,
            margin=dict(l=20, r=20, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#334155"),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown(
            f'<div style="font-size:0.88rem; color:#334155; line-height:1.55;">{sim_note}</div>',
            unsafe_allow_html=True,
        )

    with res_right:
        st.markdown(
            '<div class="section-kicker">DEKOMPOSISI RISIKO INDIVIDU</div>'
            '<div class="section-title">6 Faktor Paling Memengaruhi Prediksi Ini</div>',
            unsafe_allow_html=True,
        )
        scaler_step = lr_model.named_steps["scaler"]
        lr_step = lr_model.named_steps["model"]
        x_scaled = scaler_step.transform(X_sim)[0]
        contrib = pd.Series(x_scaled * lr_step.coef_[0], index=feature_cols)
        top6 = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(6).sort_values()
        top6_labels = [FEATURE_LABELS_ID.get(c, c) for c in top6.index]
        top6_colors = [COLORS["crimson"] if v > 0 else COLORS["teal"] for v in top6.values]

        fig_ind = go.Figure(
            go.Bar(
                x=top6.values,
                y=top6_labels,
                orientation="h",
                marker_color=top6_colors,
                text=[f"{v:+.2f}" for v in top6.values],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Kontribusi Log-Odds: %{x:+.3f}<extra></extra>",
            )
        )
        fig_ind.add_vline(x=0, line_color="#334155", line_width=1.2)
        apply_editorial_layout(fig_ind, height=325, legend_top=False)
        max_abs = max(abs(float(top6.min())), abs(float(top6.max())), 0.25)
        fig_ind.update_layout(
            xaxis_title="Kontribusi Log-Odds (Merah = Menaikkan, Teal = Menurunkan)",
            yaxis_title="",
            xaxis_range=[-max_abs * 1.28, max_abs * 1.28],
        )
        st.plotly_chart(fig_ind, use_container_width=True)

    st.caption(
        "Catatan Akademik: Hasil simulasi berasal dari model Logistic Regression (SMOTE + optimasi F2-score) "
        "pada Stroke Prediction Dataset untuk keperluan edukasi dan skrining awal, bukan pengganti diagnosis medis profesional."
    )
