# AI Likely Seller — CRE Lead Scoring Engine

> Ranks commercial real estate property owners by their likelihood to sell, using XGBoost, live macroeconomic data, and CRM engagement signals.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006AA7?logo=xgboost&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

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
| 📊 **Dashboard tab** | Validation AUC, Precision@10%, hot lead count, Treasury trend chart |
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

Evaluated with:
- **ROC-AUC** on a 25% held-out test split
- **Precision@10%** — how accurate the top-decile predictions are

When no ground-truth labels are provided, heuristic labels are synthesized from the same features (hold duration, CRM engagement, building age, owner age) to allow the model to train and demonstrate ranking behavior.

---

## Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/kanishkgohil/ai-likely-seller.git
cd ai-likely-seller

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run likely_seller_demo.py
```

The app opens at `http://localhost:8501`. A 15-property Arizona sample dataset loads automatically — upload your own CSV to score real leads.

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
├── sample_properties.csv   # 15-property AZ demo dataset
├── kanishk_property.csv    # Larger real-world dataset (95 properties)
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

**Kanishk Gohil** · [LinkedIn](https://linkedin.com/in/kanishkgohil) · [GitHub](https://github.com/kanishkgohil)
