"""Feature engineering, held-out evaluation, the demo data, and an end-to-end app run."""

import csv
import io
import logging
import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

import generate_demo_data  # noqa: E402
import likely_seller_demo as app  # noqa: E402

DEMO = ROOT / "demo_properties.csv"


def test_demo_csv_is_what_the_generator_produces():
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(generate_demo_data.HEADER)
    writer.writerows(generate_demo_data.build_rows())
    assert DEMO.read_text().replace("\r\n", "\n") == buffer.getvalue().replace("\r\n", "\n")


def test_demo_data_is_synthetic_and_labelled():
    df = pd.read_csv(DEMO, dtype={"Owner.Phone": str})
    phones = df["Owner.Phone"].dropna()
    assert phones.str.match(r"^48055501\d\d$").all(), "only reserved 555-01xx numbers"
    assert 0.08 < df["label_sold_next_year"].mean() < 0.3


@pytest.fixture(scope="module")
def features():
    return app.engineer_features(pd.read_csv(DEMO))


def test_engineered_features(features):
    raw = pd.read_csv(DEMO)
    assert (features["years_since_last_sale"] == 2024 - pd.to_datetime(raw["Last Trans Date"]).dt.year).all()
    assert features["days_since_last_touch"].min() == 0, "recency is measured from the data's latest touch"
    assert features["contact_completeness"].between(0, 1).all()
    assert not features[app.FEATURE_COLUMNS].isna().any().any()


def test_precision_at_k():
    y = pd.Series([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
    score = pd.Series([0.9, 0.8, 0.7, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    assert app.precision_at_k(y, score, 0.1) == 1.0
    assert app.precision_at_k(y, score, 0.2) == 0.5
    assert app.precision_at_k(pd.Series([0, 0]), pd.Series([0.1, 0.2])) is None


def test_model_beats_the_rule_of_thumb_on_held_out_data():
    _, metrics = app.train_model(pd.read_csv(DEMO))
    assert metrics["n_test"] == 200
    assert metrics["auc"] > 0.7
    assert metrics["auc"] > metrics["baseline_auc"]
    assert metrics["prec_at_10"] > 0.15 * 2, "top decile is at least twice the base rate"


def test_app_runs_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "likely_seller_demo.py"), default_timeout=180).run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Properties scored"] == "800"
    assert int(metrics["Hot leads"].replace(",", "")) > 0
    assert any("Demo mode" in i.value for i in at.info)
