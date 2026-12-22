
"""Deamand Planner: forecast, inventory risk and a plain-English planner assistant.
Run:  streamlit run app.py
"""
from pathlib import Path
import sys

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from forecast import multi_backtest, forecast_future, HORIZON  # noqa: E402
from inventory import project  # noqa: E402
from assistant import ask  # noqa: E402

st.set_page_config(page_title="Demand Planner", layout="wide")


@st.cache_data
def load():
    sales = pd.read_csv(ROOT / "data/weekly_sales.csv", parse_dates=["week"])
    skus = pd.read_csv(ROOT / "data/sku_master.csv")
    bt, scores = multi_backtest(sales)
    fc = forecast_future(sales)
    risk = project(fc, skus)
    summary = scores.groupby("method")[["WAPE", "Bias"]].mean().reset_index().sort_values("WAPE")
    monthly = (fc.assign(month=fc.week.dt.strftime("%Y-%m"))
               .groupby(["category", "month"]).forecast.sum().round().reset_index()
               .rename(columns={"forecast": "units"}))
    return sales, skus, bt, summary, fc, risk, monthly


sales, skus, bt, summary, fc, risk, monthly = load()
last_actual = sales.dropna(subset=["units"]).week.max()
labels = {"model": "LightGBM model", "seasonal_naive": "Same week last year",
          "moving_avg_4": "Last 4-week average"}

st.title("Demand Planner")
st.caption(f"Synthetic data: 24 SKUs across 6 categories, weekly history to {last_actual.date()}. "
           f"Forecast horizon {HORIZON} weeks.")

m = summary.set_index("method")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast error (WAPE)", f"{m.loc['model','WAPE']:.1%}",
          f"{(m.loc['model','WAPE'] - m.loc['seasonal_naive','WAPE'])*100:+.1f} pts vs last-year baseline",
          delta_color="inverse")
c2.metric("SKUs to expedite", int((risk.status == "Expedite").sum()))
c3.metric("SKUs to reorder", int((risk.status == "Reorder").sum()))
c4.metric("Revenue at risk (inside lead time)", f"${risk.revenue_at_risk.sum():,.0f}")

tab_risk, tab_sku, tab_acc, tab_ask = st.tabs(
    ["Inventory risk", "SKU forecast", "Accuracy", "Ask the planner"])

with tab_risk:
    status = st.multiselect("Status", ["Expedite", "Reorder", "Overstock", "OK"],
                            default=["Expedite", "Reorder", "Overstock"])
    view = risk[risk.status.isin(status)]
    st.dataframe(view[["sku", "category", "status", "on_hand", "weeks_of_cover_now",
                       "inbound_units", "inbound_week", "lead_time_weeks", "stockout_week",
                       "order_by_week", "suggested_order_qty", "revenue_at_risk"]],
                 hide_index=True, use_container_width=True)
    st.caption("Expedite = runs out before a new order can arrive. Reorder = runs out later; "
               "order by the date shown. Suggested qty covers 16 weeks plus 2 weeks safety stock, "
               "net of stock on hand and open orders.")

with tab_sku:
    sku = st.selectbox("SKU", risk.sku.tolist())
    hist = sales[(sales.sku == sku) & sales.units.notna()].tail(78)
    f = fc[fc.sku == sku]
    b = bt[bt.sku == sku]
    fig = go.Figure()
    fig.add_scatter(x=hist.week, y=hist.units, name="Actual", line=dict(color="#4a5568"))
    fig.add_scatter(x=b.week, y=b.model, name="Backtest forecast", line=dict(color="#3182ce", dash="dot"))
    fig.add_scatter(x=f.week, y=f.forecast, name="Forecast", line=dict(color="#3182ce", width=3))
    promo = f[f.promo == 1]
    fig.add_scatter(x=promo.week, y=promo.forecast, mode="markers", name="Planned promo",
                    marker=dict(color="#dd6b20", size=9))
    fig.update_layout(height=420, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="Units / week",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
    r = risk[risk.sku == sku].iloc[0]
    st.write(f"**{r.status}** · on hand {r.on_hand:,} · forecast {r.forecast_16wk:,} units over 16 weeks · "
             f"stockout {r.stockout_week or 'none in horizon'}")

with tab_acc:
    show = summary.assign(method=summary.method.map(labels))
    show["WAPE"] = (show.WAPE * 100).round(1).astype(str) + "%"
    show["Bias"] = (show.Bias * 100).round(1).astype(str) + "%"
    st.dataframe(show, hide_index=True)
    st.caption("Rolling-origin backtest: the model was trained 3 times, each time only on data "
               "before a cutoff, and scored on the 16 weeks after it. WAPE = total absolute error / "
               "total actual units. Negative bias = under-forecasting.")
    by_cat = (bt.groupby("category")
              .apply(lambda d: pd.Series({
                  "Model WAPE": (d.units - d.model).abs().sum() / d.units.sum(),
                  "Last-year WAPE": (d.units - d.seasonal_naive).abs().sum() / d.units.sum()}),
                  include_groups=False)
              .reset_index())
    st.dataframe(by_cat.assign(**{c: by_cat[c].map("{:.1%}".format) for c in ["Model WAPE", "Last-year WAPE"]}),
                 hide_index=True)

with tab_ask:
    st.write("Ask about stockouts, orders, overstock, a SKU (e.g. DEC-101) or accuracy.")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for role, text in st.session_state.chat:
        st.chat_message(role).markdown(text)
    q = st.chat_input("e.g. Which SKUs need to be expedited?")
    if q:
        st.chat_message("user").markdown(q)
        answer, engine = ask(q, risk, monthly, summary)
        st.chat_message("assistant").markdown(answer)
        st.caption(f"Answered by: {engine}. Numbers come from the forecast tables, not the language model.")
        st.session_state.chat += [("user", q), ("assistant", answer)]
