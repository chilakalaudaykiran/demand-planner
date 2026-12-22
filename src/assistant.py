"""'Ask the planner': answers plain-English questions about the forecast.

The numbers always come from pandas, never from the language model. The model
only gets a compact table of computed facts and is told to answer from it.
With no API key set, a small rule-based fallback answers the common questions,
so the demo runs offline.
"""
import os
import re

import pandas as pd

SYSTEM = (
    "You are a demand-planning assistant for a consumer-products company. "
    "Answer ONLY from the tables provided. Quote SKUs, dates and quantities exactly. "
    "If the tables do not contain the answer, say so. Keep answers under 120 words, "
    "and end with one recommended action."
)


def _context(risk: pd.DataFrame, monthly: pd.DataFrame, scores: pd.DataFrame) -> str:
    return (
        "INVENTORY RISK BY SKU (next 16 weeks):\n" + risk.to_csv(index=False)
        + "\nFORECAST UNITS BY CATEGORY AND MONTH:\n" + monthly.to_csv(index=False)
        + "\nBACKTEST ACCURACY (WAPE, lower is better):\n" + scores.to_csv(index=False)
    )


def ask_llm(question: str, risk, monthly, scores) -> str:
    import anthropic
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=os.getenv("PLANNER_MODEL", "claude-sonnet-5-5"),
        max_tokens=400,
        system=SYSTEM,
        messages=[{"role": "user",
                   "content": _context(risk, monthly, scores) + "\nQUESTION: " + question}],
    )
    return msg.content[0].text


def _fmt(df: pd.DataFrame, cols) -> str:
    return "\n".join("- " + ", ".join(f"{c}: {r[c]}" for c in cols) for _, r in df.iterrows())


def ask_rules(question: str, risk: pd.DataFrame, monthly: pd.DataFrame, scores: pd.DataFrame) -> str:
    q = question.lower()
    sku = re.search(r"\b([a-z]{3}-\d{3})\b", q)
    if sku:
        row = risk[risk.sku.str.lower() == sku.group(1)]
        if row.empty:
            return f"I don't have {sku.group(1).upper()} in the data."
        r = row.iloc[0]
        txt = (f"{r.sku} ({r.category}) is **{r.status}**. On hand {r.on_hand} units "
               f"(~{r.weeks_of_cover_now} weeks of cover), forecast {r.forecast_16wk} units over 16 weeks.")
        if r.status in ("Expedite", "Reorder"):
            txt += (f" Projected stockout week of {r.stockout_week}. Suggest ordering "
                    f"{r.suggested_order_qty} units by {r.order_by_week} (lead time {r.lead_time_weeks} wks).")
        return txt
    if any(w in q for w in ["expedit", "urgent", "right now", "immediately"]):
        d = risk[risk.status == "Expedite"]
        return "SKUs that will run out before a new order can land:\n" + _fmt(
            d, ["sku", "stockout_week", "suggested_order_qty", "revenue_at_risk"]) if len(d) else "Nothing needs expediting."
    if any(w in q for w in ["stockout", "run out", "run short", "short"]):
        d = risk[risk.status.isin(["Expedite", "Reorder"])].head(8)
        return "Earliest projected stockouts:\n" + _fmt(d, ["sku", "status", "stockout_week", "order_by_week"])
    if any(w in q for w in ["order", "buy", "reorder", "purchase"]):
        d = risk[risk.suggested_order_qty > 0].sort_values("order_by_week").head(8)
        return "Orders to place, soonest first:\n" + _fmt(d, ["sku", "suggested_order_qty", "order_by_week"])
    if any(w in q for w in ["overstock", "too much", "excess"]):
        d = risk[risk.status == "Overstock"]
        return ("SKUs with excess stock:\n" + _fmt(d, ["sku", "on_hand", "projected_end_cover_weeks"])
                if len(d) else "No SKUs are overstocked.")
    if any(w in q for w in ["accura", "wape", "error", "baseline", "good is"]):
        d = scores.assign(WAPE=(scores.WAPE * 100).round(1).astype(str) + "%")
        return "Backtest WAPE (lower is better):\n" + _fmt(d, ["method", "WAPE"])
    for cat in monthly.category.unique():
        if cat.lower().split()[0] in q:
            d = monthly[monthly.category == cat].assign(units=lambda x: x.units.astype(int))
            return (f"{cat} forecast by month (first and last months are partial):\n"
                    + _fmt(d, ["month", "units"]))
    return ("Try: 'What needs expediting?', 'Which SKUs run out first?', 'What should I order?', "
            "'Any overstock?', 'Tell me about DEC-101', or 'How accurate is the forecast?'")


def ask(question: str, risk, monthly, scores) -> tuple[str, str]:
    if os.getenv("ANTHROPIC_API_KEY"):
        try:
            return ask_llm(question, risk, monthly, scores), "LLM"
        except Exception as e:  # fall back rather than break the demo
            return ask_rules(question, risk, monthly, scores) + f"\n\n_(LLM unavailable: {e})_", "rules"
    return ask_rules(question, risk, monthly, scores), "rules"
