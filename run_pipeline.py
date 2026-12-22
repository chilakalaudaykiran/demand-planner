"""Run the full pipeline: backtest, forecast, inventory risk. Writes CSVs to outputs/."""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "src"))
from forecast import multi_backtest, forecast_future  # noqa: E402
from inventory import project  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "outputs"


def main():
    sales = pd.read_csv(ROOT / "data/weekly_sales.csv", parse_dates=["week"])
    skus = pd.read_csv(ROOT / "data/sku_master.csv")

    bt, scores = multi_backtest(sales)
    summary = (scores.groupby("method")[["WAPE", "Bias"]].mean()
               .sort_values("WAPE"))
    print("Backtest, 3 folds x 16 weeks (lower WAPE is better):")
    print((summary * 100).round(1).astype(str) + "%")

    fc = forecast_future(sales)
    risk = project(fc, skus)
    print("\nStatus counts:", risk.status.value_counts().to_dict())
    print(risk.head(8).to_string(index=False))

    OUT.mkdir(exist_ok=True)
    bt.to_csv(OUT / "backtest_predictions.csv", index=False)
    scores.to_csv(OUT / "backtest_scores.csv", index=False)
    fc.to_csv(OUT / "forecast.csv", index=False)
    risk.to_csv(OUT / "inventory_risk.csv", index=False)


if __name__ == "__main__":
    main()
