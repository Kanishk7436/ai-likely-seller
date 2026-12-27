# AI Likely Seller — CRE Lead Scoring Engine

> Ranks commercial real estate property owners by their likelihood to sell, using XGBoost, live macroeconomic data, and CRM engagement signals.

[![CI](https://github.com/Kanishk7436/ai-likely-seller/actions/workflows/ci.yml/badge.svg)](https://github.com/Kanishk7436/ai-likely-seller/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006AA7?logo=xgboost&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

![Dashboard: held-out AUC against a rule-of-thumb baseline, precision in the top decile, hot leads and the live Treasury rate](docs/dashboard.jpg)

---

## What it does

Commercial real estate brokers need to know *which* property owners are most likely to sell before the owners call a competitor. This tool automates that prioritization.

Given a CSV of properties and owner data, the app:

1. **Engineers 25 features** from property records, ownership data, and CRM activity logs
2. **Pulls live 10-year Treasury yield** from the Federal Reserve (FRED) as a macro feature — lower financing costs signal stronger buyer demand
3. **Trains an XGBoost classifier** on-the-fly (or on your labeled data if provided)
4. **Scores and ranks every property**, surfacing "Hot" leads with plain-English explanations for why each one scores high

---

## Features

| Feature | Description |
|---|---|
| 📊 **Dashboard tab** | Held-out AUC with its lift over a rule-of-thumb baseline, held-out Precision@10%, hot lead count, Treasury trend chart |
| 🏆 **Feature importance** | Horizontal bar chart of the 12 most predictive signals |
| 📈 **Score distribution** | Histogram showing Hot vs. Nurture split across the full portfolio |
| 🎯 **Lead table** | Ranked table with score, status badge, and top-3 reasons per lead |
| 🗺️ **Map view** | Geographic plot of all scored properties sized by sell probability |
| 🔍 **Data health** | Column completeness audit with incomplete-row drill-down |
| ⬇️ **CSV export** | Download the ranked lead list for handoff to sales |
| 🎚️ **Sidebar controls** | Adjust building-age filter, display count, and hot-lead threshold live |

---

## ML Design

### Features (25 total)

**Property signals**
- Years since last sale, log sale price, price per building SF / lot SF
- Lot-to-building ratio, log lot SF, log building SF
- Building age, stories, property type encoding, lat/lon

**Macro context**
- Live 10-year Treasury yield (via FRED API, no key required)

**CRM & contact signals**
- CRM events (30-day), positive CRM signals (90-day)
- Days since last touch, BOV delivered flag, BOV activity (90-day)
- Owner age, contact completeness score (name + phone + company)

### Model

**XGBoost Classifier** — `n_estimators=220`, `max_depth=4`, `learning_rate=0.08`, `subsample=0.9`

Evaluated on a stratified 25% held-out split the model never trains on:
- **ROC-AUC**, shown next to its lift over a broker's **rule of thumb** (held 7–14 years, a BOV delivered, older owner)
- **Precision@10%**: the share of the top decile of held-out properties that actually sold

### Demo data: a synthetic world with a known answer

`demo_properties.csv` holds 800 made-up Phoenix-metro properties from [`generate_demo_data.py`](generate_demo_data.py). Whether each one "sold next year" is drawn from a **stated seller process** — owners tend to sell 7–14 years after buying, as they age, after a broker's valuation, and while in recent contact — **plus per-owner noise the model cannot see**. That makes the demo a fair test of one question: *can the pipeline recover a real signal from noisy features?* All names are invented and phone numbers use the reserved 555-01xx range.

### Results: model vs. baselines

5-fold stratified cross-validation on the demo set (`python evaluate.py`, also run in CI):

| Method | AUC (mean ± sd) |
|---|---|
| XGBoost (the app's model) | 0.804 ± 0.017 |
| Logistic regression | 0.832 ± 0.027 |
| Rule of thumb | 0.745 ± 0.045 |
| Years since last sale only | 0.583 ± 0.022 |

Both learned models clearly beat the heuristics. **Logistic regression edges out XGBoost here**, which is expected: the demo's seller process adds its factors together, the shape a linear model fits best. Gradient-boosted trees earn their keep when real outcomes depend on interactions (an older owner *and* a recent BOV). On real data, choose by the same cross-validation rather than by reputation.

### Limitations (read before trusting the scores)

- **The demo outcomes are synthetic.** The scores above show the pipeline recovers a known signal; they are **not** evidence of real-world accuracy, and the app says so on the dashboard.
- **Uploads without labels fall back to heuristic labels** built from the same features the model trains on, so any score shown for them only confirms the pipeline runs.
- **What a real evaluation needs:** a few hundred properties with actual sold / not-sold outcomes and a time-based split (train on earlier years, test on later ones), compared against the same baselines.

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/Kanishk7436/ai-likely-seller.git
cd ai-likely-seller

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run likely_seller_demo.py
```

The app opens at `http://localhost:8501`. The 800-property synthetic demo set loads automatically — upload your own CSV to score real leads.

```bash
pip install pytest && pytest   # features, held-out metrics, demo data, and an end-to-end app run
python evaluate.py             # the model-vs-baselines table above
```

| Lead table | Map view |
|---|---|
| ![Ranked leads with reasons](docs/leads.jpg) | ![Map of scored properties](docs/map.jpg) |

---

## Input Format

Upload a CSV with these columns (headers matched case-insensitively):

| Required | Optional (boosts accuracy) |
|---|---|
| `property_key`, `property name` | `property type`, `prop sub-type` |
| `address`, `city`, `state`, `zip code`, `county`, `parcel` | `crm_events_30d`, `crm_positive_90d` |
| `lot sf`, `building sf`, `year built`, `stories` | `crm_last_touch_date`, `crm_bov_90d` |
| `latitude`, `longitude` | `bov_delivered`, `owner_age` |
| `last trans date`, `last trans price` | `label_sold_next_year` (for supervised training) |
| `owner.company`, `owner.contact name`, `owner.phone` | |

---

## Project Structure

```
ai-likely-seller/
├── likely_seller_demo.py   # Streamlit app + ML pipeline
├── generate_demo_data.py   # Builds the synthetic demo set from a stated seller process
├── demo_properties.csv     # 800-property demo set (generated, deterministic)
├── evaluate.py             # Cross-validated model vs. baseline comparison
├── tests/                  # pytest suite, run in CI
├── requirements.txt
└── README.md
```

---

## Tech Stack

- **[Streamlit](https://streamlit.io/)** — interactive web UI with zero boilerplate
- **[XGBoost](https://xgboost.readthedocs.io/)** — gradient-boosted trees for sell-probability scoring
- **[scikit-learn](https://scikit-learn.org/)** — train/test split, ROC-AUC evaluation
- **[Altair](https://altair-viz.github.io/)** — declarative charts (feature importance, score histogram, rate trend)
- **[FRED API](https://fred.stlouisfed.org/)** — live 10-year Treasury yield (no API key required)
- **[pandas](https://pandas.pydata.org/) / [NumPy](https://numpy.org/)** — feature engineering pipeline

---

## Author

**Kanishk Gohil** · [LinkedIn](https://linkedin.com/in/kanishkgohil) · [GitHub](https://github.com/Kanishk7436)
