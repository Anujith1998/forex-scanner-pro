"""Technical indicators. All calculations are causal (each row uses only past data)."""
from __future__ import annotations

import numpy as np
import pandas as pd

INDICATOR_COLUMNS = [
    "EMA20", "EMA50", "EMA200", "RSI", "MACD", "MACD_SIGNAL", "ATR",
    "PRIOR20_HIGH", "PRIOR20_LOW",
]


def indicators(raw: pd.DataFrame) -> pd.DataFrame:
    """Add EMA/RSI/MACD/ATR/prior-range columns.

    Mid prices (open/high/low/close) drive every indicator. Any bid/ask columns
    are carried through untouched. ``bar_no`` counts candles from the start of
    the supplied history so callers can skip the EMA200 warm-up period.
    """
    d = raw.copy()
    d["bar_no"] = np.arange(len(d))
    d["EMA20"] = d.close.ewm(span=20, adjust=False).mean()
    d["EMA50"] = d.close.ewm(span=50, adjust=False).mean()
    d["EMA200"] = d.close.ewm(span=200, adjust=False).mean()
    delta = d.close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - 100 / (1 + rs)
    d.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100
    ema12 = d.close.ewm(span=12, adjust=False).mean()
    ema26 = d.close.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_SIGNAL"] = d.MACD.ewm(span=9, adjust=False).mean()
    prev = d.close.shift(1)
    tr = pd.concat([d.high - d.low, (d.high - prev).abs(), (d.low - prev).abs()], axis=1).max(axis=1)
    d["ATR"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    d["PRIOR20_HIGH"] = d.high.shift(1).rolling(20).max()
    d["PRIOR20_LOW"] = d.low.shift(1).rolling(20).min()
    return d.dropna(subset=INDICATOR_COLUMNS)


def has_bid_ask(df: pd.DataFrame) -> bool:
    cols = ["bid_open", "bid_high", "bid_low", "bid_close", "ask_open", "ask_high", "ask_low", "ask_close"]
    return all(c in df.columns for c in cols) and not df[cols].isna().all().any()
