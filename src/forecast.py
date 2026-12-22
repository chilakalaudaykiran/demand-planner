"""Weekly demand forecasting: one LightGBM model across all SKUs, compared
against two simple baselines a planner would otherwise use.

Direct strategy: every lag feature is at least HORIZON weeks old, so the same
model can forecast all 16 weeks ahead without feeding its own predictions back.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb

HORIZON = 16
LAGS = [HORIZON, HORIZON + 1, HORIZON + 2, 52, 53]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["sku", "week"]).copy()
    g = df.groupby("sku").units
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    df["roll4"] = shifted.groupby(df.sku).transform(lambda s: s.rolling(4).mean())
    df["roll13"] = shifted.groupby(df.sku).transform(lambda s: s.rolling(13).mean())
    # year-over-year momentum: recent level vs the same weeks a year earlier
    ly13 = g.shift(HORIZON + 52).groupby(df.sku).transform(lambda s: s.rolling(13).mean())
    df["yoy_ratio"] = df.roll13 / ly13
    df["woy"] = df.week.dt.isocalendar().week.astype(int)
    df["woy_sin"] = np.sin(2 * np.pi * df.woy / 52)
    df["woy_cos"] = np.cos(2 * np.pi * df.woy / 52)
    df["discount"] = 1 - df.price / df.groupby("sku").price.transform("max")
    df["sku_code"] = df.sku.astype("category").cat.codes
    df["cat_code"] = df.category.astype("category").cat.codes
    return df


FEATURES = [f"lag_{l}" for l in LAGS] + ["roll4", "roll13", "yoy_ratio", "woy", "woy_sin", "woy_cos",
                                         "price", "discount", "promo", "holiday",
                                         "sku_code", "cat_code"]


def fit(train: pd.DataFrame) -> lgb.LGBMRegressor:
    train = train.dropna(subset=["units", "lag_53"])
    model = lgb.LGBMRegressor(objective="tweedie", n_estimators=600, learning_rate=0.03,
                              num_leaves=31, min_child_samples=20, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                              random_state=7)
    model.fit(train[FEATURES], train.units)
    return model


def baselines(df: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Seasonal naive (same week last year) and the trailing 4-week average at cutoff."""
    df = df.sort_values(["sku", "week"]).copy()
    df["seasonal_naive"] = df.groupby("sku").units.shift(52)
    last4 = (df[df.week <= cutoff].groupby("sku").units
             .apply(lambda s: s.tail(4).mean()).rename("moving_avg_4"))
    return df.merge(last4, on="sku", how="left")


def wape(actual, pred) -> float:
    return float(np.abs(actual - pred).sum() / actual.sum())


def bias(actual, pred) -> float:
    return float((pred - actual).sum() / actual.sum())


def backtest(sales: pd.DataFrame, cutoff: pd.Timestamp):
    """Train on data up to cutoff, score the next HORIZON weeks."""
    feats = add_features(sales)
    model = fit(feats[feats.week <= cutoff])
    test = feats[(feats.week > cutoff) & (feats.week <= cutoff + pd.Timedelta(weeks=HORIZON))].copy()
    test["model"] = np.clip(model.predict(test[FEATURES]), 0, None)
    test = test.merge(baselines(sales, cutoff)[["sku", "week", "seasonal_naive", "moving_avg_4"]],
                      on=["sku", "week"])
    scores = {m: dict(WAPE=wape(test.units, test[m]), Bias=bias(test.units, test[m]))
              for m in ["model", "seasonal_naive", "moving_avg_4"]}
    return test, pd.DataFrame(scores).T


def multi_backtest(sales: pd.DataFrame, n_folds: int = 3):
    """Rolling-origin backtest: several cutoffs, each scored on its next 16 weeks."""
    last = sales.dropna(subset=["units"]).week.max()
    results, frames = [], []
    for k in range(n_folds, 0, -1):
        cutoff = last - pd.Timedelta(weeks=HORIZON * k)
        test, scores = backtest(sales, cutoff)
        scores["cutoff"] = cutoff.date()
        results.append(scores.reset_index(names="method"))
        test["cutoff"] = cutoff
        frames.append(test)
    return pd.concat(frames), pd.concat(results)


def forecast_future(sales: pd.DataFrame) -> pd.DataFrame:
    feats = add_features(sales)
    last = sales.dropna(subset=["units"]).week.max()
    model = fit(feats[feats.week <= last])
    fut = feats[feats.week > last].copy()
    fut["forecast"] = np.clip(model.predict(fut[FEATURES]), 0, None)
    return fut[["week", "sku", "category", "price", "promo", "holiday", "forecast"]]
