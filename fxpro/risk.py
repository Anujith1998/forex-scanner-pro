"""Pip maths, position sizing, currency exposure and correlation checks."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from .config import GOLD


def split_pair(pair: str) -> tuple[str, str]:
    base, quote = pair.split("/")
    return base, quote


def pip_size(pair: str, instrument_spec: dict | None = None) -> float:
    """Broker-defined pip size when OANDA metadata is available, otherwise the FX convention."""
    if instrument_spec and instrument_spec.get("pipLocation") is not None:
        return 10.0 ** int(instrument_spec["pipLocation"])
    if pair == GOLD:
        return 0.01
    return 0.01 if pair.endswith("JPY") else 0.0001


def price_decimals(pair: str, instrument_spec: dict | None = None) -> int:
    if instrument_spec and instrument_spec.get("displayPrecision") is not None:
        return int(instrument_spec["displayPrecision"])
    if pair == GOLD or pair.endswith("JPY"):
        return 3
    return 5


def fmt_price(pair: str, value, instrument_spec: dict | None = None) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "—"
    if not np.isfinite(v):
        return "—"
    return f"{v:.{price_decimals(pair, instrument_spec)}f}"


def units_precision(instrument_spec: dict | None) -> int:
    if instrument_spec and instrument_spec.get("tradeUnitsPrecision") is not None:
        return int(instrument_spec["tradeUnitsPrecision"])
    return 0


def units_for_risk(risk_cash: float, stop_distance_price: float, quote_to_account: float,
                   precision: int = 0) -> float:
    """Units so that a stop-loss costs about ``risk_cash`` in the account currency.

    P/L per unit = price move (in the quote currency) x conversion to the account
    currency. The result is rounded *down* so the planned risk is never exceeded.
    """
    if not (risk_cash > 0 and stop_distance_price > 0 and quote_to_account and quote_to_account > 0):
        return 0.0
    raw = risk_cash / (stop_distance_price * quote_to_account)
    factor = 10 ** max(0, int(precision))
    return math.floor(raw * factor) / factor


def pip_value(pair: str, units: float, quote_to_account: float, instrument_spec: dict | None = None) -> float:
    """Value of a one-pip move for ``units`` units, in the account currency."""
    return pip_size(pair, instrument_spec) * float(units) * float(quote_to_account)


def pnl_account(direction: str, entry: float, exit_price: float, units: float, quote_to_account: float) -> float:
    sign = 1.0 if direction == "BUY" else -1.0
    return sign * (float(exit_price) - float(entry)) * float(units) * float(quote_to_account)


def currency_exposure(positions) -> pd.DataFrame:
    """Net exposure per currency, in R (1R = one trade's planned risk).

    ``positions`` is an iterable of (pair, direction, risk_R). Buying EUR/USD is
    long EUR and short USD, so it adds +R to EUR and -R to USD.
    """
    net = defaultdict(float)
    count = defaultdict(int)
    for pair, direction, r in positions:
        base, quote = split_pair(pair)
        sign = 1.0 if direction == "BUY" else -1.0
        net[base] += sign * r
        net[quote] -= sign * r
        count[base] += 1
        count[quote] += 1
    rows = [{"Currency": c, "Net exposure (R)": round(v, 2), "Trades involved": count[c]}
            for c, v in net.items()]
    if not rows:
        return pd.DataFrame(columns=["Currency", "Net exposure (R)", "Trades involved"])
    df = pd.DataFrame(rows)
    return df.reindex(df["Net exposure (R)"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def correlated_setups(setups, threshold: float = 0.7, lookback: int = 100) -> list[dict]:
    """Find pairs of setups that are effectively the same bet.

    ``setups`` holds dicts with Pair, Signal and Raw (a candle DataFrame).
    Effective correlation = return correlation x direction(a) x direction(b), so
    BUY EUR/USD + SELL USD/CHF shows up as highly correlated, as it should.
    """
    items = [s for s in setups if s.get("Signal") in ("BUY", "SELL") and s.get("Raw") is not None]
    out = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i], items[j]
            ra = np.log(a["Raw"]["close"].astype(float)).diff()
            rb = np.log(b["Raw"]["close"].astype(float)).diff()
            joined = pd.concat([ra, rb], axis=1, join="inner").dropna().tail(lookback)
            if len(joined) < 30:
                continue
            corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
            if not np.isfinite(corr):
                continue
            sa = 1 if a["Signal"] == "BUY" else -1
            sb = 1 if b["Signal"] == "BUY" else -1
            eff = corr * sa * sb
            if eff >= threshold:
                out.append({"Setup A": f"{a['Signal']} {a['Pair']}", "Setup B": f"{b['Signal']} {b['Pair']}",
                            "Effective correlation": round(eff, 2)})
    return sorted(out, key=lambda r: -r["Effective correlation"])
