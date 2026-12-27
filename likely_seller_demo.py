import io
from datetime import datetime, timedelta
from typing import Iterable, List

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

FEATURE_COLUMNS: List[str] = [
    "years_since_last_sale",
    "sale_price_log",
    "price_per_building_sf",
    "price_per_lot_sf",
    "lot_to_building_ratio",
    "lot_sf_log",
    "building_sf_log",
    "building_age",
    "interest_rate",
    "crm_events_30d",
    "crm_positive_90d",
    "days_since_last_touch",
    "bov_delivered_flag",
    "crm_bov_90d",
    "owner_age",
    "floors_max",
    "stories_flag",
    "lat",
    "lon",
    "property_type_encoded",
    "property_sub_type_encoded",
    "contact_name_flag",
    "contact_phone_flag",
    "owner_company_flag",
    "contact_completeness",
]

FEATURE_LABELS = {
    "years_since_last_sale": "Years Since Last Sale",
    "sale_price_log": "Log Sale Price",
    "price_per_building_sf": "Price / Building SF",
    "price_per_lot_sf": "Price / Lot SF",
    "lot_to_building_ratio": "Lot-to-Building Ratio",
    "lot_sf_log": "Log Lot SF",
    "building_sf_log": "Log Building SF",
    "building_age": "Building Age",
    "interest_rate": "10Y Treasury Rate",
    "crm_events_30d": "CRM Events (30d)",
    "crm_positive_90d": "Positive CRM Signals (90d)",
    "days_since_last_touch": "Days Since Last Touch",
    "bov_delivered_flag": "BOV Delivered",
    "crm_bov_90d": "BOV Activity (90d)",
    "owner_age": "Owner Age",
    "floors_max": "Stories",
    "stories_flag": "Low-Rise Flag",
    "lat": "Latitude",
    "lon": "Longitude",
    "property_type_encoded": "Property Type",
    "property_sub_type_encoded": "Property Sub-Type",
    "contact_name_flag": "Contact Name Present",
    "contact_phone_flag": "Phone Present",
    "owner_company_flag": "Owner Company Present",
    "contact_completeness": "Contact Completeness",
}

LABEL_COLUMN = "label_sold_next_year"
CACHE_VERSION = "demo-800-v3"

INCOMING_COLUMN_MAP = {
    "property_key": "property_id",
    "property type": "property_type",
    "prop sub type": "property_sub_type",
    "prop sub-type": "property_sub_type",
    "property name": "property_name",
    "address": "address",
    "city": "city",
    "state": "state",
    "zip code": "zip_code",
    "zipcode": "zip_code",
    "county": "county",
    "parcel": "parcel",
    "lot sf": "lot_sf",
    "building sf": "building_sf",
    "year built": "year_built",
    "stories": "floors_max",
    "latitude": "latitude",
    "longitude": "longitude",
    "last trans date": "last_sale_date",
    "last transaction date": "last_sale_date",
    "last trans price": "last_sale_price",
    "last transaction price": "last_sale_price",
    "owner company": "owner_company",
    "owner.company": "owner_company",
    "owner contact name": "owner_contact_name",
    "owner.contact name": "owner_contact_name",
    "owner phone": "owner_phone",
    "owner.phone": "owner_phone",
    "owner age": "owner_age",
    "crm events 30d": "crm_events_30d",
    "crm positive 90d": "crm_positive_90d",
    "crm bov 90d": "crm_bov_90d",
    "crm last touch date": "crm_last_touch_date",
    "bov delivered": "bov_delivered_flag",
    "bov_delivered": "bov_delivered_flag",
    "date modified": "date_modified",
    "modified by": "modified_by",
    "date verified": "date_verified",
    "verified by": "verified_by",
    LABEL_COLUMN: LABEL_COLUMN,
}

REQUIRED_COLUMNS = [
    "property_id",
    "property_name",
    "address",
    "county",
    "parcel",
    "lot_sf",
    "building_sf",
    "year_built",
    "floors_max",
    "latitude",
    "longitude",
    "last_sale_date",
    "last_sale_price",
    "owner_company",
    "owner_contact_name",
    "owner_phone",
]


def apply_theme():
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        /* Hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 50%, #0369a1 100%);
            border-radius: 20px;
            padding: 36px 40px 32px;
            margin-bottom: 28px;
            position: relative;
            overflow: hidden;
        }
        .hero-banner::before {
            content: '';
            position: absolute;
            top: -40px; right: -40px;
            width: 220px; height: 220px;
            background: radial-gradient(circle, rgba(14,165,233,0.25) 0%, transparent 70%);
            border-radius: 50%;
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            color: #f0f9ff;
            margin: 0 0 8px;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            font-size: 1rem;
            color: #bae6fd;
            margin: 0 0 20px;
            max-width: 560px;
        }
        .pill-row { display: flex; gap: 8px; flex-wrap: wrap; }
        .pill {
            display: inline-flex; align-items: center; gap: 5px;
            padding: 4px 12px;
            border-radius: 999px;
            background: rgba(255,255,255,0.12);
            color: #e0f2fe;
            font-size: 12px;
            font-weight: 500;
            border: 1px solid rgba(255,255,255,0.15);
        }

        /* Section headers */
        .section-header {
            font-size: 1rem;
            font-weight: 700;
            color: #0f172a;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin-bottom: 12px;
            padding-bottom: 8px;
            border-bottom: 2px solid #e2e8f0;
        }

        /* Lead status badges */
        .badge-hot {
            display: inline-block;
            background: #fef2f2;
            color: #dc2626;
            border: 1px solid #fecaca;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.04em;
        }
        .badge-nurture {
            display: inline-block;
            background: #fffbeb;
            color: #d97706;
            border: 1px solid #fde68a;
            padding: 2px 10px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.04em;
        }

        /* How it works cards */
        .how-step {
            background: #f8fafc;
            border-radius: 14px;
            padding: 18px 20px;
            border-left: 4px solid #0ea5e9;
            margin-bottom: 10px;
        }
        .how-step h4 { margin: 0 0 4px; color: #0f172a; font-size: 0.9rem; }
        .how-step p { margin: 0; color: #475569; font-size: 0.82rem; }

        /* Streamlit metric tweaks */
        [data-testid="stMetric"] {
            background: #f8fafc;
            border-radius: 14px;
            padding: 16px 20px;
            border: 1px solid #e2e8f0;
        }
        [data-testid="stMetricLabel"] { font-weight: 600; color: #475569; font-size: 0.8rem; }
        [data-testid="stMetricValue"] { color: #0f172a; }

        /* Sidebar polish */
        [data-testid="stSidebar"] { background: #f8fafc; }
        [data-testid="stSidebar"] .stSlider label { font-size: 0.85rem; font-weight: 500; }

        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] { gap: 6px; }
        .stTabs [data-baseweb="tab"] {
            height: 44px;
            border-radius: 10px 10px 0 0;
            font-weight: 600;
            font-size: 0.85rem;
        }

        /* Download button */
        .stDownloadButton button {
            background: #0ea5e9;
            color: white;
            border: none;
            border-radius: 10px;
            font-weight: 600;
        }
        .stDownloadButton button:hover { background: #0284c7; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _canonical(col: str) -> str:
    col = col.replace(" ", " ").replace("\x00", "")
    col = col.encode("ascii", "ignore").decode("ascii", "ignore")
    clean = "".join(ch if ch.isalnum() else " " for ch in col)
    return " ".join(clean.lower().split())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    canon_map = {_canonical(k): v for k, v in INCOMING_COLUMN_MAP.items()}
    for col in df.columns:
        key = _canonical(col)
        if key in canon_map:
            mapping[col] = canon_map[key]
    return df.rename(columns=mapping)


def missing_required_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in REQUIRED_COLUMNS if col not in df.columns]


def _validate_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")


def _coerce_numeric(df: pd.DataFrame, numeric_cols: Iterable[str]) -> pd.DataFrame:
    data = df.copy()
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
        else:
            data[col] = pd.NA
    return data


def engineer_features(raw_df: pd.DataFrame, interest_rate: float | None = None) -> pd.DataFrame:
    df_norm = normalize_columns(raw_df)
    _validate_columns(df_norm, REQUIRED_COLUMNS)

    df = df_norm.copy()
    df["last_sale_date"] = pd.to_datetime(df["last_sale_date"], errors="coerce")
    if "crm_last_touch_date" in df.columns:
        df["crm_last_touch_date"] = pd.to_datetime(df["crm_last_touch_date"], errors="coerce")
    df = _coerce_numeric(
        df,
        [
            "lot_sf", "building_sf", "year_built", "floors_max",
            "latitude", "longitude", "last_sale_price",
            "crm_events_30d", "crm_positive_90d", "bov_delivered_flag",
            "crm_bov_90d", "owner_age",
        ],
    )

    numeric_fill = [
        "lot_sf", "building_sf", "year_built", "floors_max",
        "latitude", "longitude", "last_sale_price",
        "crm_events_30d", "crm_positive_90d", "bov_delivered_flag",
        "crm_bov_90d", "owner_age",
    ]
    for col in numeric_fill:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median()).infer_objects(copy=False)

    df["years_since_last_sale"] = 2024 - df["last_sale_date"].dt.year
    if df["years_since_last_sale"].isna().any():
        df["years_since_last_sale"] = df["years_since_last_sale"].fillna(
            df["years_since_last_sale"].median()
        )
    df["sale_price_log"] = np.log1p(df["last_sale_price"])
    df["price_per_building_sf"] = df["last_sale_price"] / df["building_sf"].replace(0, np.nan)
    df["price_per_lot_sf"] = df["last_sale_price"] / df["lot_sf"].replace(0, np.nan)
    df["lot_to_building_ratio"] = df["lot_sf"] / df["building_sf"].replace(0, np.nan)
    df["lot_sf_log"] = np.log1p(df["lot_sf"])
    df["building_sf_log"] = np.log1p(df["building_sf"])
    df["building_age"] = 2024 - df["year_built"]
    df["stories_flag"] = (df["floors_max"] <= 2).astype(float)
    df["lat"] = df["latitude"]
    df["lon"] = df["longitude"]
    df["interest_rate"] = interest_rate if interest_rate is not None else 4.25

    df["crm_events_30d"] = df.get("crm_events_30d", pd.Series(0, index=df.index)).fillna(0)
    df["crm_positive_90d"] = df.get("crm_positive_90d", pd.Series(0, index=df.index)).fillna(0)
    df["bov_delivered_flag"] = (
        df.get("bov_delivered_flag", pd.Series(0, index=df.index)).fillna(0).clip(upper=1)
    )
    df["crm_bov_90d"] = df.get("crm_bov_90d", pd.Series(0, index=df.index)).fillna(0)
    df["owner_age"] = df.get("owner_age", pd.Series(np.nan, index=df.index))
    if df["owner_age"].isna().any():
        fallback = df["owner_age"].median()
        df["owner_age"] = df["owner_age"].fillna(fallback if not pd.isna(fallback) else 55)

    if "crm_last_touch_date" in df.columns:
        # Measure recency from the data's own snapshot (its latest touch), so a saved
        # export scores the same next month as it does today.
        as_of = df["crm_last_touch_date"].max()
        as_of = pd.Timestamp.today() if pd.isna(as_of) else as_of
        df["days_since_last_touch"] = (as_of - df["crm_last_touch_date"]).dt.days.clip(lower=0)
    else:
        df["days_since_last_touch"] = pd.Series(np.nan, index=df.index)
    if df["days_since_last_touch"].isna().any():
        median_touch = df["days_since_last_touch"].median()
        df["days_since_last_touch"] = df["days_since_last_touch"].fillna(
            60 if pd.isna(median_touch) else median_touch
        )

    df["property_type_encoded"] = (
        df.get("property_type", pd.Series("other", index=df.index))
        .astype(str).str.lower()
        .map(lambda x: 0.9 if "mobile" in x else 0.8 if "storage" in x else 0.6 if "industrial" in x else 0.5)
    )
    df["property_sub_type_encoded"] = (
        df.get("property_sub_type", pd.Series("", index=df.index))
        .astype(str).str.len().clip(upper=50) / 50
    )

    df["contact_name_flag"] = df["owner_contact_name"].notna() & (df["owner_contact_name"].astype(str).str.len() > 0)
    df["contact_phone_flag"] = df["owner_phone"].notna() & (df["owner_phone"].astype(str).str.len() > 0)
    df["owner_company_flag"] = df["owner_company"].notna() & (df["owner_company"].astype(str).str.len() > 0)
    df["contact_completeness"] = (
        df[["contact_name_flag", "contact_phone_flag", "owner_company_flag"]].sum(axis=1) / 3
    )

    return df


def add_training_labels(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    if LABEL_COLUMN not in data.columns:
        risk = pd.Series(0.0, index=data.index)
        risk += 0.30 * data["years_since_last_sale"].between(7, 12, inclusive="both")
        risk += 0.20 * (data["contact_completeness"] < 0.67)
        risk += 0.15 * (data["contact_phone_flag"] == 0)
        risk += 0.15 * (data["building_age"] > data["building_age"].median())
        risk += 0.10 * (data["floors_max"] <= 2)
        risk += 0.10 * (data["building_sf"] <= data["building_sf"].median())
        risk += 0.10 * (data["price_per_building_sf"] < data["price_per_building_sf"].median())
        if "interest_rate" in data.columns:
            rate_series = pd.to_numeric(data["interest_rate"], errors="coerce").fillna(
                pd.to_numeric(data["interest_rate"], errors="coerce").median()
            )
            low_rate = rate_series <= rate_series.median()
            risk += 0.08 * low_rate
            risk += 0.04 * (low_rate & (data["years_since_last_sale"] <= 8))
        if "crm_positive_90d" in data.columns:
            risk += 0.10 * (data["crm_positive_90d"] > 0)
        if "days_since_last_touch" in data.columns:
            risk += 0.08 * (data["days_since_last_touch"] <= data["days_since_last_touch"].median())
        if "crm_events_30d" in data.columns:
            risk += 0.05 * (data["crm_events_30d"] > data["crm_events_30d"].median())
        if "bov_delivered_flag" in data.columns:
            risk += 0.12 * (data["bov_delivered_flag"] > 0)
        if "crm_bov_90d" in data.columns:
            risk += 0.10 * (data["crm_bov_90d"] > 0)
        if "owner_age" in data.columns:
            risk += 0.10 * (data["owner_age"] > data["owner_age"].median())
        threshold = risk.median()
        data[LABEL_COLUMN] = (risk >= threshold).astype(int)

    if data[LABEL_COLUMN].nunique() < 2 and len(data) >= 2:
        data.loc[data.index[0], LABEL_COLUMN] = 0
        data.loc[data.index[1], LABEL_COLUMN] = 1

    return data


def precision_at_k(y_true: pd.Series, y_score: pd.Series, k: float = 0.1) -> float | None:
    if len(y_true) == 0 or y_true.nunique() < 2:
        return None
    k = max(min(k, 1.0), 0.01)
    n = max(int(len(y_score) * k), 1)
    top_idx = y_score.sort_values(ascending=False).head(n).index
    return y_true.loc[top_idx].mean()


def summarize_lead(row: pd.Series) -> str:
    reasons = []
    if pd.notna(row.get("years_since_last_sale")) and 7 <= row["years_since_last_sale"] <= 12:
        reasons.append("held 7–12y")
    if pd.notna(row.get("building_age")) and row["building_age"] > 40:
        reasons.append("older asset")
    if pd.notna(row.get("price_per_building_sf")) and row["price_per_building_sf"] < row.get("price_per_lot_sf", row["price_per_building_sf"]):
        reasons.append("value vs peers")
    if pd.notna(row.get("crm_positive_90d")) and row["crm_positive_90d"] > 0:
        reasons.append("buyer interest")
    if pd.notna(row.get("days_since_last_touch")) and row["days_since_last_touch"] < 45:
        reasons.append("fresh touch")
    if pd.notna(row.get("bov_delivered_flag")) and row["bov_delivered_flag"] > 0:
        reasons.append("BOV delivered")
    if pd.notna(row.get("crm_bov_90d")) and row["crm_bov_90d"] > 0:
        reasons.append("BOV activity")
    if pd.notna(row.get("owner_age")) and row["owner_age"] > 60:
        reasons.append("older owner")
    if pd.notna(row.get("interest_rate")) and row["interest_rate"] <= 4.5:
        reasons.append("low-rate tailwind")
    return ", ".join(reasons[:3]) if reasons else "High composite score"


@st.cache_data(ttl=6 * 60 * 60)
def fetch_rates(days: int = 180) -> pd.DataFrame | None:
    end = datetime.today()
    start = end - timedelta(days=days)
    url = (
        "https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id=DGS10&cosd={start:%Y-%m-%d}&coed={end:%Y-%m-%d}"
    )
    try:
        df = pd.read_csv(url)
        # FRED has published the date column as both DATE and observation_date
        df = df.rename(columns={"DATE": "date", "observation_date": "date", "DGS10": "rate"})
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        df = df.dropna(subset=["date", "rate"])
        return df if not df.empty else None
    except Exception:
        return None  # the caller falls back to 4.25% and says so on the dashboard


def rule_of_thumb(X: pd.DataFrame) -> pd.Series:
    """The broker's heuristic the model has to beat: held 7-14 years, a BOV delivered, older owner."""
    return (X["years_since_last_sale"].between(7, 14).astype(float)
            + X["bov_delivered_flag"].astype(float) + 0.01 * X["owner_age"])


def train_model(df: pd.DataFrame, interest_rate: float | None = None):
    """Fit on 75% of the rows; every metric is measured on the 25% held out."""
    features_df = engineer_features(df, interest_rate=interest_rate)
    labeled_df = add_training_labels(features_df)
    X = labeled_df[FEATURE_COLUMNS]
    y = labeled_df[LABEL_COLUMN]

    if len(X) < 3:
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        test_size = 0.25 if len(X) > 4 else 0.4
        stratify = y if y.value_counts().min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=stratify
        )

    model = XGBClassifier(
        n_estimators=220,
        learning_rate=0.08,
        max_depth=4,
        min_child_weight=1.5,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
    )
    model.fit(X_train, y_train)

    metrics = {"auc": None, "baseline_auc": None, "prec_at_10": None, "n_test": len(y_test)}
    if y_test.nunique() > 1:
        preds = pd.Series(model.predict_proba(X_test)[:, 1], index=y_test.index)
        metrics["auc"] = roc_auc_score(y_test, preds)
        metrics["baseline_auc"] = roc_auc_score(y_test, rule_of_thumb(X_test))
        metrics["prec_at_10"] = precision_at_k(y_test, preds, 0.1)

    return model, metrics


@st.cache_data
def load_properties(file_like, cache_bust: str = "") -> pd.DataFrame:
    close_after = False
    if not hasattr(file_like, "read"):
        file_like = open(file_like, "rb")
        close_after = True

    def _read(f, header="infer", encoding=None):
        return pd.read_csv(
            f, sep=None, engine="python", header=header,
            on_bad_lines="skip", encoding_errors="ignore", encoding=encoding,
        )

    last_exc = None
    try:
        df = None
        for enc in ("utf-16le", "utf-16", None):
            try:
                if hasattr(file_like, "seek"):
                    file_like.seek(0)
                df = _read(file_like, encoding=enc)
                break
            except Exception as exc:
                # Trying the next encoding is routine, not a sign of bad rows
                last_exc = exc
                continue
        if df is None:
            raise last_exc if last_exc else RuntimeError("Failed to read CSV.")

        if missing_required_columns(normalize_columns(df)):
            if hasattr(file_like, "seek"):
                file_like.seek(0)
                df_raw = pd.read_csv(
                    file_like, sep=None, engine="python", header=None,
                    on_bad_lines="skip", encoding_errors="ignore",
                )
                header_row = None
                for idx in range(min(len(df_raw), 50)):
                    row_vals = (
                        df_raw.iloc[idx].astype(str).str.lower()
                        .str.strip().str.replace(" ", " ")
                    )
                    if row_vals.eq("property_key").any():
                        header_row = idx
                        break
                if header_row is not None:
                    if hasattr(file_like, "seek"):
                        file_like.seek(0)
                    df = _read(file_like, header=header_row, encoding=None)

        df = normalize_columns(df)
        if "last_sale_date" in df.columns:
            df["last_sale_date"] = pd.to_datetime(df["last_sale_date"], errors="coerce")
        if "last_contact_date" in df.columns:
            df["last_contact_date"] = pd.to_datetime(df["last_contact_date"], errors="coerce")
        return df
    finally:
        if close_after:
            file_like.close()


def score_properties(
    model: XGBClassifier, df: pd.DataFrame, interest_rate: float | None = None
) -> pd.DataFrame:
    engineered = engineer_features(df, interest_rate=interest_rate)
    scores = model.predict_proba(engineered[FEATURE_COLUMNS])[:, 1]
    scored = engineered.copy()
    scored["likely_seller_score"] = scores
    return scored


# ── UI render functions ────────────────────────────────────────────────────────

def render_header():
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">AI Likely Seller</div>
            <div class="hero-sub">
                Ranks commercial real estate owners by sell probability using XGBoost,
                live 10-year Treasury data, and CRM engagement signals.
            </div>
            <div class="pill-row">
                <span class="pill">⚡ XGBoost</span>
                <span class="pill">📈 Live FRED Rates</span>
                <span class="pill">🏢 CRE Lead Scoring</span>
                <span class="pill">25 ML Features</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> dict:
    st.sidebar.markdown("### Filters")
    max_building_age = st.sidebar.slider(
        "Max building age (years)", min_value=0, max_value=120, value=80, step=1
    )
    top_n = st.sidebar.slider(
        "Leads to display", min_value=5, max_value=100, value=25, step=5
    )
    threshold = st.sidebar.slider(
        "Hot-lead threshold", min_value=0.0, max_value=1.0, value=0.65, step=0.01,
        help="Properties scoring above this are flagged as Hot leads."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small style='color:#64748b'>Adjust filters to explore how the lead list "
        "changes. Download from the Lead Table tab.</small>",
        unsafe_allow_html=True,
    )
    return {"max_building_age": max_building_age, "top_n": top_n, "threshold": threshold}


def render_how_it_works():
    with st.expander("How it works", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(
                """
                <div class="how-step">
                    <h4>1 · Feature Engineering</h4>
                    <p>25 signals extracted from property records and CRM activity:
                    hold duration, price ratios, building age, owner age, BOV history,
                    days since last touch, and more.</p>
                </div>
                <div class="how-step">
                    <h4>2 · Macro Context</h4>
                    <p>Live 10-year Treasury yield pulled from FRED is injected as a
                    feature — lower financing costs raise buyer demand and boost scores.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col2:
            st.markdown(
                """
                <div class="how-step">
                    <h4>3 · XGBoost Model</h4>
                    <p>Gradient-boosted trees trained on labeled properties
                    (held 7–12 years, older assets, active CRM signals).
                    Outputs a 0–1 sell-probability score per property.</p>
                </div>
                <div class="how-step">
                    <h4>4 · Lead Prioritization</h4>
                    <p>Properties ranked by score. "Hot" leads exceed the configurable
                    threshold. Each lead shows the top 3 reasons driving its score.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_dashboard_metrics(
    metrics: dict,
    n_scored: int,
    n_hot: int,
    interest_rate: float,
    rate_change: float | None,
    rates_df: pd.DataFrame | None,
):
    c1, c2, c3, c4, c5 = st.columns(5)
    auc, baseline = metrics["auc"], metrics["baseline_auc"]
    c1.metric("Held-out AUC", f"{auc:.3f}" if auc else "N/A",
              f"{auc - baseline:+.3f} vs rule of thumb" if auc and baseline else None,
              help=f"Area under the ROC curve on {metrics['n_test']} properties the model never saw in "
                   "training. The rule of thumb ranks by held 7-14 years, BOV delivered and owner age.")
    c2.metric("Precision@10%", f"{metrics['prec_at_10']:.0%}" if metrics["prec_at_10"] is not None else "N/A",
              help="Share of the top 10% of held-out properties by score that actually sold.")
    c3.metric("Properties scored", f"{n_scored:,}")
    c4.metric("Hot leads", f"{n_hot:,}",
              help="Properties exceeding the hot-lead threshold.")
    c5.metric("10Y Treasury", f"{interest_rate:.2f}%",
              f"{rate_change:+.2f} vs ~week" if rate_change is not None else "FRED offline: assumed",
              delta_color="normal" if rate_change is not None else "off",
              help="Live rate from FRED — lower rates raise buyer demand.")

    if rates_df is not None and len(rates_df) > 5:
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("10-Year Treasury trend (180 days)", expanded=False):
            chart = (
                alt.Chart(rates_df)
                .mark_area(
                    line={"color": "#0ea5e9", "strokeWidth": 2},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color="rgba(14,165,233,0.25)", offset=0),
                            alt.GradientStop(color="rgba(14,165,233,0.02)", offset=1),
                        ],
                        x1=1, x2=1, y1=1, y2=0,
                    ),
                )
                .encode(
                    x=alt.X("date:T", title=""),
                    y=alt.Y("rate:Q", title="Yield (%)", scale=alt.Scale(zero=False)),
                    tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("rate:Q", title="Rate", format=".2f")],
                )
                .properties(height=180)
            )
            st.altair_chart(chart, use_container_width=True)


def render_feature_importance(model: XGBClassifier):
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    importances.index = [FEATURE_LABELS.get(f, f) for f in importances.index]
    top = importances.nlargest(12).reset_index()
    top.columns = ["Feature", "Importance"]

    chart = (
        alt.Chart(top)
        .mark_bar(cornerRadiusEnd=6)
        .encode(
            x=alt.X("Importance:Q", title="Feature Importance (XGBoost gain)", axis=alt.Axis(format=".2f")),
            y=alt.Y("Feature:N", sort="-x", title=""),
            color=alt.Color(
                "Importance:Q",
                scale=alt.Scale(scheme="blues"),
                legend=None,
            ),
            tooltip=["Feature", alt.Tooltip("Importance:Q", format=".4f")],
        )
        .properties(height=340, title="Top 12 Predictive Features")
        .configure_title(fontSize=13, fontWeight=600, color="#0f172a")
        .configure_axis(labelFontSize=12, titleFontSize=11)
    )
    st.altair_chart(chart, use_container_width=True)


def render_score_histogram(scored_df: pd.DataFrame, threshold: float):
    plot_df = scored_df[["likely_seller_score"]].copy()
    plot_df["Lead Type"] = plot_df["likely_seller_score"].apply(
        lambda s: "Hot" if s >= threshold else "Nurture"
    )

    chart = (
        alt.Chart(plot_df)
        .mark_bar(opacity=0.85, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "likely_seller_score:Q",
                bin=alt.Bin(step=0.05),
                title="Likely Seller Score",
                axis=alt.Axis(format=".0%"),
            ),
            y=alt.Y("count():Q", title="Properties"),
            color=alt.Color(
                "Lead Type:N",
                scale=alt.Scale(domain=["Hot", "Nurture"], range=["#dc2626", "#94a3b8"]),
            ),
            tooltip=[
                alt.Tooltip("likely_seller_score:Q", bin=alt.Bin(step=0.05), title="Score range"),
                alt.Tooltip("count():Q", title="Count"),
                "Lead Type:N",
            ],
        )
        .properties(height=260, title="Score Distribution")
        .configure_title(fontSize=13, fontWeight=600, color="#0f172a")
        .configure_axis(labelFontSize=11, titleFontSize=11)
        .configure_legend(titleFontSize=11, labelFontSize=11)
    )
    st.altair_chart(chart, use_container_width=True)


def render_lead_table(scored_df: pd.DataFrame, threshold: float, top_n: int):
    if scored_df.empty:
        st.warning("No rows to display with the current filters.")
        return

    display_df = scored_df.copy()
    display_df["Status"] = display_df["likely_seller_score"].apply(
        lambda s: "Hot" if s >= threshold else "Nurture"
    )
    display_df = display_df.sort_values("likely_seller_score", ascending=False)
    display_df.insert(0, "Rank", range(1, len(display_df) + 1))
    display_df["Why"] = display_df.apply(summarize_lead, axis=1)
    display_df["Score"] = display_df["likely_seller_score"].map("{:.1%}".format)

    show_cols = [
        "Rank", "property_id", "property_name", "address", "county",
        "Score", "Status", "Why",
        "years_since_last_sale", "building_age", "building_sf",
        "price_per_building_sf", "contact_completeness",
        "crm_events_30d", "crm_positive_90d", "days_since_last_touch",
        "bov_delivered_flag", "owner_age",
    ]
    col_rename = {
        "property_id": "ID", "property_name": "Property", "address": "Address",
        "county": "County", "years_since_last_sale": "Hold (yrs)",
        "building_age": "Bldg Age", "building_sf": "Bldg SF",
        "price_per_building_sf": "$/SF", "contact_completeness": "Contact%",
        "crm_events_30d": "CRM 30d", "crm_positive_90d": "Positive 90d",
        "days_since_last_touch": "Days Touch", "bov_delivered_flag": "BOV",
        "owner_age": "Owner Age",
    }
    trimmed = display_df[show_cols].head(top_n).rename(columns=col_rename)

    st.dataframe(
        trimmed, use_container_width=True, height=440, hide_index=True,
        column_config={
            "$/SF": st.column_config.NumberColumn(format="$%.0f"),
            "Bldg SF": st.column_config.NumberColumn(format="%d"),
        },
    )

    csv_buffer = io.StringIO()
    display_df.head(top_n).to_csv(csv_buffer, index=False)
    st.download_button(
        "⬇ Download leads as CSV",
        data=csv_buffer.getvalue(),
        file_name="likely_seller_leads.csv",
        mime="text/csv",
    )


def render_map_view(scored_df: pd.DataFrame, threshold: float):
    map_df = scored_df[["lat", "lon", "likely_seller_score", "property_name", "address"]].dropna(
        subset=["lat", "lon"]
    )
    if map_df.empty:
        st.info("No valid coordinates found in the dataset for map view.")
        return

    map_df = map_df.rename(columns={"lat": "latitude", "lon": "longitude"})
    map_df["Score"] = map_df["likely_seller_score"].map("{:.1%}".format)
    map_df["Status"] = map_df["likely_seller_score"].apply(
        lambda s: "Hot" if s >= threshold else "Nurture"
    )

    col_info, col_map = st.columns([1, 3])
    with col_info:
        st.markdown("**Legend**")
        st.markdown("🔴 Hot lead (above threshold)")
        st.markdown("🟡 Nurture lead")
        st.markdown(f"**{len(map_df):,}** properties plotted")
        hot_count = (map_df["likely_seller_score"] >= threshold).sum()
        st.metric("Hot on map", hot_count)

    with col_map:
        st.map(
            map_df.rename(columns={"latitude": "latitude", "longitude": "longitude"}),
            latitude="latitude",
            longitude="longitude",
            size="likely_seller_score",
        )

    with st.expander("Map data table"):
        st.dataframe(
            map_df.sort_values("likely_seller_score", ascending=False)
            [["property_name", "address", "Score", "Status", "latitude", "longitude"]],
            use_container_width=True,
            hide_index=True,
        )


def render_data_health(df: pd.DataFrame):
    missing_schema = missing_required_columns(df)
    if missing_schema:
        st.error(f"Missing required columns: {', '.join(missing_schema)}")
        st.caption(f"Columns in upload: {', '.join(df.columns)}")
        return

    present_cols = [c for c in REQUIRED_COLUMNS if c in df.columns]
    missing_counts = df[present_cols].isna().sum()
    missing_cols = missing_counts[missing_counts > 0]

    st.markdown(f"**{len(df):,} properties loaded · {len(df.columns)} columns**")

    if missing_cols.empty:
        st.success("All required fields are fully populated.")
    else:
        st.warning(f"{len(missing_cols)} column(s) have missing values.")
        completeness = pd.DataFrame({
            "Column": missing_cols.index,
            "Missing rows": missing_cols.values,
            "Completeness": [f"{(1 - v / len(df)):.0%}" for v in missing_cols.values],
        })
        st.dataframe(completeness, hide_index=True, use_container_width=True)

        incomplete_rows = df[df[present_cols].isna().any(axis=1)]
        if not incomplete_rows.empty:
            with st.expander(f"Show {min(len(incomplete_rows), 10)} incomplete rows"):
                display_cols = ["property_id", "property_name", "address"] + list(missing_cols.index)
                st.dataframe(
                    incomplete_rows[[c for c in display_cols if c in incomplete_rows.columns]].head(10),
                    use_container_width=True, hide_index=True,
                )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="AI Likely Seller",
        page_icon="🏢",
        layout="wide",
        menu_items={
            "About": "AI-powered CRE seller lead scoring · Built with XGBoost + Streamlit",
        },
    )
    apply_theme()
    render_header()
    render_how_it_works()

    controls = render_sidebar()

    # ── Data loading ──────────────────────────────────────────────────────────
    with st.container():
        st.markdown('<div class="section-header">Load Data</div>', unsafe_allow_html=True)
        col_upload, col_info = st.columns([2, 1])

        with col_upload:
            uploaded = st.file_uploader(
                "Upload your property CSV",
                type=["csv"],
                help=(
                    "Required columns (case-insensitive): property_key, property name, address, "
                    "county, parcel, lot sf, building sf, year built, stories, latitude, longitude, "
                    "last trans date, last trans price, owner.company, owner.contact name, owner.phone. "
                    "Optional: property type, prop sub-type, crm_* columns, owner_age, label_sold_next_year."
                ),
            )

        with col_info:
            st.info(
                "No CSV? A synthetic demo set of 800 Phoenix-metro properties loads "
                "automatically. Upload your own to score real leads.",
                icon="ℹ️",
            )

    # ── Rates ─────────────────────────────────────────────────────────────────
    rates = fetch_rates()
    interest_rate = 4.25
    rate_change = None
    if rates is not None and not rates.empty:
        interest_rate = float(rates.iloc[-1]["rate"])
        rate_change = float(interest_rate - rates.iloc[-6:]["rate"].mean()) if len(rates) >= 6 else 0.0

    # ── Resolve datasets ──────────────────────────────────────────────────────
    sample_df = load_properties("demo_properties.csv", cache_bust=CACHE_VERSION)
    scoring_df = sample_df
    training_df = sample_df
    training_note = "Training on the synthetic demo set (generate_demo_data.py)."
    labels_are_real = False

    if uploaded:
        try:
            scoring_df = load_properties(uploaded, cache_bust=CACHE_VERSION)
            st.success(f"Loaded **{len(scoring_df):,}** properties from your upload.")
        except Exception as exc:
            st.error(f"Could not read uploaded file: {exc}")
            st.stop()

        if LABEL_COLUMN in scoring_df.columns:
            use_uploaded = st.checkbox(
                "Train on uploaded data (uses `label_sold_next_year` column)", value=True
            )
            if use_uploaded:
                training_df = scoring_df
                training_note = "Training on uploaded data with provided labels."
                labels_are_real = True
        else:
            training_note = (
                "No `label_sold_next_year` column detected — "
                "training on sample data, scoring your upload."
            )

    missing_cols_schema = missing_required_columns(scoring_df)
    if missing_cols_schema:
        st.error(
            f"Missing required columns: {', '.join(missing_cols_schema)}. "
            "Check that headers match the expected names (case-insensitive)."
        )
        st.stop()

    # ── Train + score ─────────────────────────────────────────────────────────
    with st.spinner("Training XGBoost model…"):
        try:
            model, metrics = train_model(training_df, interest_rate=interest_rate)
        except Exception as exc:
            st.error(f"Model training failed: {exc}")
            st.stop()

    scored_df = score_properties(model, scoring_df, interest_rate=interest_rate)

    if controls["max_building_age"] < 120:
        scored_df = scored_df[scored_df["building_age"] <= controls["max_building_age"]]

    # ── Derived metrics ───────────────────────────────────────────────────────
    n_hot = int((scored_df["likely_seller_score"] >= controls["threshold"]).sum())

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_dash, tab_leads, tab_map, tab_health = st.tabs(
        ["📊  Dashboard", "🎯  Lead Table", "🗺️  Map View", "🔍  Data Health"]
    )

    with tab_dash:
        render_dashboard_metrics(
            metrics, len(scored_df), n_hot, interest_rate, rate_change, rates
        )
        if not labels_are_real:
            st.info(
                "Demo mode: the outcomes are synthetic, drawn from a known seller pattern plus noise "
                "the model can't see (generate_demo_data.py). The held-out scores show the pipeline "
                "recovers that signal; they are not real-world accuracy. Upload a CSV with a "
                "`label_sold_next_year` column of actual outcomes to measure it on your market."
            )
        st.markdown("<br>", unsafe_allow_html=True)
        col_feat, col_hist = st.columns([1, 1])
        with col_feat:
            render_feature_importance(model)
        with col_hist:
            render_score_histogram(scored_df, controls["threshold"])

        st.caption(f"Model note: {training_note}")

    with tab_leads:
        render_lead_table(scored_df, controls["threshold"], controls["top_n"])

    with tab_map:
        render_map_view(scored_df, controls["threshold"])

    with tab_health:
        render_data_health(scoring_df)


if __name__ == "__main__":
    main()
