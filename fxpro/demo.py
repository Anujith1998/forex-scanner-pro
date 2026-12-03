"""Synthetic market data for trying the app without an OANDA connection.

Prices are random walks with trending phases. They are NOT real market data and
must never be used for trading decisions.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from .config import ALL_INSTRUMENTS, GOLD, GRANULARITY, INTERVAL_DURATION
from .market import is_market_open
from .oanda import OandaClient, OandaError, TTLCache, RateLimiter

ANCHORS = {
    "EUR/USD": 1.08, "GBP/USD": 1.27, "USD/JPY": 150.0, "USD/CHF": 0.88, "AUD/USD": 0.66,
    "USD/CAD": 1.37, "NZD/USD": 0.61, "EUR/GBP": 0.85, "EUR/JPY": 162.0, "GBP/JPY": 190.0,
    "AUD/JPY": 99.0, "EUR/CHF": 0.95, "GBP/CHF": 1.12, "CAD/JPY": 109.0, "CHF/JPY": 170.0,
    "AUD/CAD": 0.90, "EUR/CAD": 1.48, "GBP/CAD": 1.74, "NZD/JPY": 91.0, "AUD/NZD": 1.08,
    "EUR/AUD": 1.64, "GBP/AUD": 1.92, "NZD/CAD": 0.84, "CAD/CHF": 0.64, "AUD/CHF": 0.58,
    "NZD/CHF": 0.54, "EUR/NZD": 1.77, "GBP/NZD": 2.08, GOLD: 2400.0,
}


def _seed(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class DemoClient(OandaClient):
    is_demo = True

    def __init__(self, account_currency: str = "USD"):
        self.token = "demo"
        self.environment = "practice"
        self.timeout = 0
        self.limiter = RateLimiter(1000)
        self.cache = TTLCache()
        self._currency = account_currency

    def _get(self, *args, **kwargs):
        raise OandaError("Demo mode does not call OANDA.")

    def account_id(self) -> str:
        return "DEMO-000"

    def account_summary(self) -> dict:
        return {"currency": self._currency, "balance": "10000", "NAV": "10000"}

    def instruments(self) -> dict:
        out = {}
        for p in ALL_INSTRUMENTS:
            name = p.replace("/", "_")
            if p == GOLD:
                out[name] = {"name": name, "pipLocation": -2, "displayPrecision": 3,
                             "tradeUnitsPrecision": 0, "minimumTradeSize": "1"}
            else:
                jpy = p.endswith("JPY")
                out[name] = {"name": name, "pipLocation": -2 if jpy else -4, "displayPrecision": 3 if jpy else 5,
                             "tradeUnitsPrecision": 0, "minimumTradeSize": "1"}
        return out

    def _spread(self, pair: str) -> float:
        if pair == GOLD:
            return 0.25
        pip = 0.01 if pair.endswith("JPY") else 0.0001
        majors = {"EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD", "NZD/USD"}
        return (1.0 if pair in majors else 2.2) * pip

    def candles(self, pair: str, interval: str, count: int = 300, price: str = "MBA") -> pd.DataFrame:
        if interval not in GRANULARITY:
            raise ValueError(f"Unsupported candle interval: {interval}")
        if pair not in ANCHORS:
            raise OandaError(f"{pair} is not available in demo mode.")
        key = ("candles", pair, interval, int(count), price)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        step = INTERVAL_DURATION[interval]
        # Latest completed candle start, aligned to the interval.
        now = pd.Timestamp.now(tz="UTC")
        if interval == "1week":
            last = (now - pd.Timedelta(days=now.weekday() + 3)).floor("D") + pd.Timedelta(hours=22)
        elif interval == "1day":
            last = now.floor("D") - pd.Timedelta(days=1) + pd.Timedelta(hours=22)
        else:
            last = now.floor(f"{int(step.total_seconds() // 60)}min") - step
        times, t = [], last
        while len(times) < count:
            if interval in ("1week",) or is_market_open(t):
                times.append(t)
            t = t - step
        times = times[::-1]
        n = len(times)
        rng = np.random.default_rng(_seed(pair, interval))
        minutes = step.total_seconds() / 60
        sigma = (0.010 if pair == GOLD else 0.006) * np.sqrt(minutes / 1440)
        # Draw newest-first so longer requests extend the same series further back.
        shocks = rng.standard_normal(n) * sigma
        regime_len = 180
        regime_rng = np.random.default_rng(_seed(pair, interval, "regimes"))
        regimes = regime_rng.choice([0.22, -0.22, 0.0], size=n // regime_len + 2)
        drift = np.repeat(regimes, regime_len)[:n] * sigma
        rets = (shocks + drift)[::-1]  # oldest-first log returns
        suffix = np.cumsum(rets[::-1])[::-1]  # suffix[i] = sum(rets[i:])
        closes = ANCHORS[pair] * np.exp(-(suffix - rets))  # newest close == anchor
        opens = np.r_[closes[0] * np.exp(-rets[0]), closes[:-1]]
        wick_rng = np.random.default_rng(_seed(pair, interval, "wicks", n))
        wiggle = np.abs(wick_rng.standard_normal((2, n))) * sigma * 0.6 * closes
        highs = np.maximum(opens, closes) + wiggle[0]
        lows = np.minimum(opens, closes) - wiggle[1]
        df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes},
                          index=pd.DatetimeIndex(times, name="datetime"))
        half = self._spread(pair) / 2
        for f in ("open", "high", "low", "close"):
            df[f"bid_{f}"] = df[f] - half
            df[f"ask_{f}"] = df[f] + half
        self.cache.set(key, df, 60)
        return df

    def quotes(self, pairs, fresh: bool = False) -> dict:
        out = {}
        for p in dict.fromkeys(pairs):
            if p not in ANCHORS:
                continue
            last = float(self.candles(p, "15min", 5)["close"].iloc[-1])
            jitter = 1 + np.random.default_rng().normal(0, 0.0002)
            mid = last * jitter
            half = self._spread(p) / 2
            out[p] = {"bid": mid - half, "ask": mid + half, "mid": mid,
                      "time": pd.Timestamp.now(tz="UTC").isoformat(), "tradeable": True}
        return out
