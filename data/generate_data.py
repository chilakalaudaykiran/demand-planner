"""Generate synthetic weekly sales and inventory data for a consumer-products
company that sells outdoor storage, furniture and garage products.

All data is made up. Nothing here comes from any real company.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
OUT = Path(__file__).parent

# category -> (peak week of year, seasonal strength, base weekly units range, price range)
CATEGORIES = {
    "Deck Boxes":        (20, 0.85, (180, 420), (79, 189)),
    "Outdoor Furniture": (22, 0.95, (90, 260), (99, 399)),
    "Sheds":             (17, 0.80, (25, 80), (399, 1299)),
    "Planters":          (16, 0.90, (150, 380), (19, 69)),
    "Garage Shelving":   (40, 0.35, (120, 300), (59, 179)),
    "Storage Cabinets":  (44, 0.30, (70, 190), (129, 349)),
}
SKUS_PER_CATEGORY = 4
START = pd.Timestamp("2023-12-24")  # a Sunday
N_WEEKS = 156                        # 3 years of weekly history
FUTURE_WEEKS = 16                    # planned promos/prices are known ahead


def seasonal_curve(woy: np.ndarray, peak: int, strength: float) -> np.ndarray:
    # smooth annual bump centred on the peak week
    angle = 2 * np.pi * (woy - peak) / 52.0
    return 1.0 + strength * np.cos(angle)


def main() -> None:
    weeks = pd.date_range(START, periods=N_WEEKS + FUTURE_WEEKS, freq="W-SUN")
    rows, skus = [], []
    for cat, (peak, strength, base_rng, price_rng) in CATEGORIES.items():
        for i in range(SKUS_PER_CATEGORY):
            sku = f"{cat.split()[0][:3].upper()}-{100 + i}"
            base = RNG.uniform(*base_rng)
            list_price = round(RNG.uniform(*price_rng), 2)
            trend = RNG.normal(0.0015, 0.002)            # weekly growth
            elasticity = RNG.uniform(1.2, 2.2)
            lead_time = int(RNG.choice([4, 6, 8, 10]))
            skus.append(dict(sku=sku, category=cat, list_price=list_price,
                             lead_time_weeks=lead_time))
            for t, wk in enumerate(weeks):
                woy = wk.isocalendar().week
                promo = int(RNG.random() < 0.08)
                discount = RNG.choice([0.10, 0.15, 0.20, 0.25]) if promo else 0.0
                price = round(list_price * (1 - discount), 2)
                holiday = int(woy in (21, 22, 26, 27, 35, 36, 47, 48))  # Memorial, July 4, Labor Day, Black Friday
                level = base * (1 + trend) ** t
                mu = (level * seasonal_curve(np.array(woy), peak, strength)
                      * (1 + elasticity * discount) * (1 + 0.12 * holiday))
                units = RNG.negative_binomial(n=20, p=20 / (20 + mu))
                rows.append(dict(week=wk, sku=sku, category=cat, units=units if t < N_WEEKS else np.nan,
                                 price=price, promo=promo, holiday=holiday))

    sales = pd.DataFrame(rows)
    sku_df = pd.DataFrame(skus)

    # inventory snapshot at the end of history + one open purchase order per SKU
    last_week = weeks[N_WEEKS - 1]
    # planners size stock off the same season last year
    ly = sales[(sales.week > last_week - pd.Timedelta(weeks=52))
               & (sales.week <= last_week - pd.Timedelta(weeks=52 - FUTURE_WEEKS))]
    recent = ly.groupby("sku").units.mean()
    # a realistic mix: a few SKUs dangerously thin, a few heavy, most in between
    covers = np.concatenate([RNG.uniform(1.5, 3, 3), RNG.uniform(30, 40, 4),
                             RNG.uniform(10, 20, len(sku_df) - 7)])
    RNG.shuffle(covers)
    inv = []
    for s, cover in zip(sku_df.itertuples(), covers):
        weekly = recent[s.sku]                     # some SKUs thin, some heavy
        po_week = int(RNG.integers(2, 11))
        inv.append(dict(sku=s.sku, on_hand=int(weekly * cover),
                        inbound_units=int(weekly * RNG.uniform(2, 5)),
                        inbound_week=po_week))
    sku_df = sku_df.merge(pd.DataFrame(inv), on="sku")

    sales.to_csv(OUT / "weekly_sales.csv", index=False)
    sku_df.to_csv(OUT / "sku_master.csv", index=False)
    print(f"{sales.sku.nunique()} SKUs, {N_WEEKS} weeks history, last actual week {last_week.date()}")


if __name__ == "__main__":
    main()
