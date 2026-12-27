"""
Generate demo_properties.csv: 800 synthetic Phoenix-metro commercial properties
with a `label_sold_next_year` outcome.

Every row is made up (names are invented and phone numbers use the reserved 555-01xx
range). The outcome comes from a known "seller process" defined below plus random
noise the model cannot see, so the demo shows whether the pipeline recovers a real
signal from the features, rather than re-learning a rule it was handed.

    python generate_demo_data.py          # rewrites demo_properties.csv
"""

import csv
import math
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 7
N = 800
REFERENCE_DATE = date(2024, 12, 31)  # "today" for CRM recency; the app measures sale age from 2024

CITIES = {  # city: (lat, lon, zip codes, weight)
    "Phoenix": (33.4484, -112.0740, ["85004", "85008", "85016", "85021", "85033", "85043"], 34),
    "Mesa": (33.4152, -111.8315, ["85201", "85203", "85210"], 14),
    "Tempe": (33.4255, -111.9400, ["85281", "85282", "85283"], 10),
    "Chandler": (33.3062, -111.8413, ["85224", "85225", "85226"], 10),
    "Glendale": (33.5387, -112.1860, ["85301", "85302", "85308"], 9),
    "Scottsdale": (33.4942, -111.9261, ["85251", "85257", "85260"], 8),
    "Gilbert": (33.3528, -111.7890, ["85233", "85234", "85296"], 8),
    "Peoria": (33.5806, -112.2374, ["85345", "85381", "85382"], 7),
}
TYPES = {  # type: (sub-types, typical building SF range, lot-to-building ratio range, stories range)
    "Self Storage": (["Drive-Up", "Climate Controlled", "Multi-Story"], (35_000, 140_000), (1.4, 3.0), (1, 3)),
    "Industrial": (["Warehouse", "Flex", "Manufacturing"], (20_000, 260_000), (1.8, 3.5), (1, 2)),
    "Mobile Home Park": (["All-Age", "55+ Community"], (8_000, 40_000), (8.0, 20.0), (1, 1)),
    "Retail": (["Strip Center", "Single Tenant", "Neighborhood Center"], (6_000, 90_000), (2.5, 5.0), (1, 2)),
    "Office": (["Suburban", "Medical", "Garden"], (10_000, 150_000), (1.5, 4.0), (1, 5)),
}
STREETS = ["Apache Blvd", "Baseline Rd", "Southern Ave", "Broadway Rd", "Camelback Rd", "Indian School Rd",
           "McDowell Rd", "Thomas Rd", "Bell Rd", "Thunderbird Rd", "Warner Rd", "Elliot Rd", "Ray Rd",
           "Dobson Rd", "Alma School Rd", "Gilbert Rd", "Val Vista Dr", "Scottsdale Rd", "Shea Blvd",
           "Glendale Ave", "Northern Ave", "Dunlap Ave", "Peoria Ave", "Olive Ave", "Chandler Blvd"]
FIRST = ["Alice", "Ben", "Carmen", "Dev", "Elena", "Frank", "Grace", "Hector", "Irene", "Jamal", "Karen", "Luis",
         "Maya", "Nate", "Olivia", "Priya", "Quinn", "Rosa", "Sam", "Tara", "Victor", "Wendy", "Yusuf", "Zoe"]
LAST = ["Butler", "Chen", "Diaz", "Evans", "Fischer", "Garcia", "Hughes", "Ibarra", "Jensen", "Kim", "Lopez",
        "Morales", "Nguyen", "Ortiz", "Patel", "Reyes", "Silva", "Turner", "Vega", "Walsh", "Young"]
COMPANY = ["Holdings LLC", "Properties LLC", "Partners LP", "Investments LLC", "Family Trust", "Capital LLC"]

HEADER = ["property_key", "Property type", "Prop Sub-Type", "Property name", "Address", "City", "State",
          "Zip code", "County", "Parcel", "Lot SF", "Building SF", "Year Built", "Stories", "Latitude",
          "Longitude", "Last Trans Date", "Last Trans Price", "Owner.Company", "Owner.Contact Name",
          "Owner.Phone", "Owner Age", "CRM Events 30d", "CRM Positive 90d", "CRM BOV 90d",
          "CRM Last Touch Date", "BOV Delivered", "label_sold_next_year"]


def seller_probability(years_held, owner_age, crm_positive, bov, crm_bov, days_since_touch, building_age, rng):
    """
    The hidden seller process. Owners tend to sell 7-14 years after buying, as they age,
    after a broker's valuation (BOV), and while a broker is in active, recent contact.
    A per-owner noise term stands for everything the data can't see (health, partners,
    a 1031 deadline), which caps how well any model can do.
    """
    z = -2.5
    z += 1.2 if 7 <= years_held <= 14 else (0.4 if years_held > 14 else -0.6)
    z += 0.045 * (owner_age - 58)
    z += 0.7 * min(crm_positive, 2)
    z += 1.0 * bov + 0.5 * (crm_bov > 0)
    z -= 0.008 * days_since_touch
    z += 0.3 * (building_age > 40)
    z += rng.gauss(0, 0.9)
    return 1 / (1 + math.exp(-z))


def build_rows():
    rng = random.Random(SEED)
    rows = []
    cities = rng.choices(list(CITIES), weights=[c[3] for c in CITIES.values()], k=N)
    for i in range(N):
        city = cities[i]
        lat0, lon0, zips, _ = CITIES[city]
        prop_type = rng.choice(list(TYPES))
        sub_types, sf_range, ratio_range, story_range = TYPES[prop_type]
        building_sf = round(rng.uniform(*sf_range), -2)
        lot_sf = round(building_sf * rng.uniform(*ratio_range), -2)
        year_built = rng.randint(1962, 2016)
        stories = rng.randint(*story_range)
        years_held = min(rng.choice([rng.randint(1, 6), rng.randint(4, 16), rng.randint(10, 28)]), 2023 - year_built)
        years_held = max(years_held, 1)
        sale_date = date(2024 - years_held, rng.randint(1, 12), rng.randint(1, 28))
        price_psf = rng.uniform(60, 240) * (1.0 + (sale_date.year - 1995) * 0.03)
        owner_age = rng.randint(34, 82)
        engaged = rng.random() < 0.45
        crm_events = rng.randint(1, 6) if engaged else rng.randint(0, 1)
        crm_positive = rng.randint(0, 2) if engaged else 0
        crm_bov = 1 if engaged and rng.random() < 0.3 else 0
        bov = 1 if (crm_bov or rng.random() < 0.08) else 0
        days_since_touch = rng.randint(3, 90) if engaged else rng.randint(60, 400)
        has_phone = rng.random() < 0.7
        first, last = rng.choice(FIRST), rng.choice(LAST)

        p = seller_probability(years_held, owner_age, crm_positive, bov, crm_bov, days_since_touch,
                               2024 - year_built, rng)
        rows.append([
            f"DEMO-{i + 1:03d}", prop_type, rng.choice(sub_types),
            f"{rng.choice(STREETS).split()[0]} {prop_type}", f"{rng.randint(100, 9999)} {rng.choice('NSEW')} {rng.choice(STREETS)}",
            city, "AZ", rng.choice(zips), "Maricopa",
            f"{rng.randint(100, 399)}-{rng.randint(10, 99)}-{rng.randint(100, 999)}",
            int(lot_sf), int(building_sf), year_built, stories,
            round(lat0 + rng.uniform(-0.06, 0.06), 4), round(lon0 + rng.uniform(-0.07, 0.07), 4),
            sale_date.isoformat(), int(round(building_sf * price_psf, -3)),
            f"{last} {rng.choice(COMPANY)}", f"{first} {last}",
            f"480555{rng.randint(100, 199):04d}" if has_phone else "",
            owner_age, crm_events, crm_positive, crm_bov,
            (REFERENCE_DATE - timedelta(days=days_since_touch)).isoformat(), bov,
            int(rng.random() < p),
        ])
    return rows


def main():
    rows = build_rows()
    path = Path(__file__).with_name("demo_properties.csv")
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(rows)
    sold = sum(r[-1] for r in rows)
    print(f"wrote {path.name}: {len(rows)} properties, {sold} sold next year ({sold / len(rows):.0%})")


if __name__ == "__main__":
    main()
