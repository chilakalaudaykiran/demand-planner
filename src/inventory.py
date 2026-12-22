"""Turn the demand forecast into planner actions.

For each SKU we roll stock forward week by week (on hand + the open purchase
order - forecast demand) and sort SKUs into four buckets:

  Expedite   - stock runs out before a new order could arrive (inside lead time)
  Reorder    - stock runs out later in the horizon; place an order by a date
  Overstock  - far more stock at the end of the horizon than demand needs
  OK         - covered
"""
import numpy as np
import pandas as pd

SAFETY_WEEKS = 2       # target buffer stock, in weeks of forecast demand
OVERSTOCK_WEEKS = 20   # more cover than this at the end of the horizon = overstock
STATUS_ORDER = {"Expedite": 0, "Reorder": 1, "Overstock": 2, "OK": 3}


def project(forecast: pd.DataFrame, skus: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in skus.itertuples():
        f = forecast[forecast.sku == s.sku].sort_values("week").reset_index(drop=True)
        start = f.week.iloc[0]
        stock, stockout_idx, short_in_lead = float(s.on_hand), None, 0.0
        for i, r in f.iterrows():
            if i + 1 == s.inbound_week:
                stock += s.inbound_units
            stock -= r.forecast
            if stock < 0 and stockout_idx is None:
                stockout_idx = i
            if i < s.lead_time_weeks and stock < 0:
                short_in_lead = -stock      # unmet demand before any new order can land
        avg_weekly = f.forecast.mean()
        demand_total = f.forecast.sum()
        end_cover = stock / avg_weekly if avg_weekly > 0 else np.inf

        if stockout_idx is not None and stockout_idx < s.lead_time_weeks:
            status = "Expedite"
        elif stockout_idx is not None:
            status = "Reorder"
        elif end_cover > OVERSTOCK_WEEKS:
            status = "Overstock"
        else:
            status = "OK"

        stockout_week = f.week.iloc[stockout_idx] if stockout_idx is not None else None
        order_by = None
        if stockout_week is not None:
            order_by = max(start, stockout_week - pd.Timedelta(weeks=s.lead_time_weeks + SAFETY_WEEKS))
        target = demand_total + SAFETY_WEEKS * avg_weekly
        suggested = max(0, int(np.ceil(target - s.on_hand - s.inbound_units)))

        rows.append(dict(
            sku=s.sku, category=s.category, status=status,
            on_hand=s.on_hand, weeks_of_cover_now=round(s.on_hand / avg_weekly, 1),
            inbound_units=s.inbound_units, inbound_week=s.inbound_week,
            lead_time_weeks=s.lead_time_weeks,
            forecast_16wk=round(demand_total), avg_weekly_forecast=round(avg_weekly, 1),
            stockout_week=stockout_week.date() if stockout_week is not None else None,
            order_by_week=order_by.date() if order_by is not None else None,
            suggested_order_qty=suggested if status in ("Expedite", "Reorder") else 0,
            projected_end_cover_weeks=round(end_cover, 1),
            revenue_at_risk=round(short_in_lead * s.list_price),
        ))
    out = pd.DataFrame(rows)
    out["_o"] = out.status.map(STATUS_ORDER)
    return out.sort_values(["_o", "stockout_week", "projected_end_cover_weeks"],
                           ascending=[True, True, False]).drop(columns="_o")
