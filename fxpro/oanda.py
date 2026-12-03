"""OANDA v20 REST client (read-only market data).

Plain Python with no Streamlit dependency, so the same client works in the app,
in the background alert worker and in tests. It never places orders.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests

from .config import GRANULARITY

MAX_COUNT_PER_REQUEST = 5000


class OandaError(RuntimeError):
    pass


class RateLimiter:
    """Spaces requests so at most ``max_per_second`` start each second (thread-safe)."""

    def __init__(self, max_per_second: float = 20.0):
        self.min_interval = 1.0 / max(max_per_second, 0.1)
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self):
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        delay = start - now
        if delay > 0:
            time.sleep(delay)


class TTLCache:
    def __init__(self):
        self._data = {}
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires, value = item
            if expires < time.monotonic():
                self._data.pop(key, None)
                return None
            return value

    def set(self, key, value, ttl: float):
        with self._lock:
            self._data[key] = (time.monotonic() + ttl, value)

    def clear(self, kind: str | None = None):
        with self._lock:
            if kind is None:
                self._data.clear()
            else:
                for k in [k for k in self._data if k[0] == kind]:
                    self._data.pop(k, None)


def _error_detail(response) -> str:
    try:
        return response.json().get("errorMessage", response.text)
    except Exception:
        return response.text


def parse_candles(candles: list[dict]) -> pd.DataFrame:
    """Completed candles -> DataFrame indexed by UTC start time.

    open/high/low/close are mid prices. bid_* and ask_* columns are added when
    OANDA returned them.
    """
    rows = []
    for c in candles:
        if not c.get("complete"):
            continue  # indicators use closed bars only
        row = {"datetime": c.get("time")}
        for side, prefix in (("mid", ""), ("bid", "bid_"), ("ask", "ask_")):
            data = c.get(side)
            if data:
                row[f"{prefix}open"] = data.get("o")
                row[f"{prefix}high"] = data.get("h")
                row[f"{prefix}low"] = data.get("l")
                row[f"{prefix}close"] = data.get("c")
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, errors="coerce")
    for col in df.columns:
        if col != "datetime":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    # Build mid from bid/ask if mid was not requested.
    if "open" not in df.columns and "bid_open" in df.columns and "ask_open" in df.columns:
        for f in ("open", "high", "low", "close"):
            df[f] = (df[f"bid_{f}"] + df[f"ask_{f}"]) / 2
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"])
    df = df.drop_duplicates(subset="datetime").sort_values("datetime").set_index("datetime")
    return df


class OandaClient:
    is_demo = False

    def __init__(self, token: str, environment: str = "practice", max_per_second: float = 20.0,
                 timeout: float = 25.0, session_factory=None):
        if not token:
            raise OandaError("An OANDA access token is required.")
        self.token = token
        self.environment = "live" if str(environment).lower() == "live" else "practice"
        self.timeout = timeout
        self.limiter = RateLimiter(max_per_second)
        self.cache = TTLCache()
        self._local = threading.local()
        self._session_factory = session_factory or requests.Session

    # ------------------------------------------------------------------ basics
    @property
    def base_url(self) -> str:
        return "https://api-fxtrade.oanda.com" if self.environment == "live" else "https://api-fxpractice.oanda.com"

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            s = self._session_factory()
            self._local.session = s
        return s

    def _get(self, path: str, params: dict | None = None, what: str = "request") -> dict:
        headers = {"Authorization": f"Bearer {self.token}", "Accept": "application/json"}
        last_exc = None
        for attempt in range(4):
            self.limiter.wait()
            try:
                r = self._session().get(f"{self.base_url}{path}", headers=headers, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(0.5 * (2 ** attempt))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                retry_after = r.headers.get("Retry-After") if hasattr(r, "headers") else None
                try:
                    wait = float(retry_after) if retry_after else 0.5 * (2 ** attempt)
                except ValueError:
                    wait = 0.5 * (2 ** attempt)
                last_exc = OandaError(f"OANDA {what} failed ({r.status_code}): {_error_detail(r)}")
                time.sleep(min(wait, 8.0))
                continue
            if not r.ok:
                raise OandaError(f"OANDA {what} failed ({r.status_code}): {_error_detail(r)}")
            return r.json()
        raise OandaError(str(last_exc) if last_exc else f"OANDA {what} failed")

    def _cached(self, key, ttl, fn):
        value = self.cache.get(key)
        if value is None:
            value = fn()
            self.cache.set(key, value, ttl)
        return value

    def clear_cache(self, kind: str | None = None):
        self.cache.clear(kind)

    # ---------------------------------------------------------------- account
    def account_id(self) -> str:
        def load():
            accounts = self._get("/v3/accounts", what="account lookup").get("accounts", [])
            if not accounts:
                raise OandaError("No OANDA v20 account was returned for this token.")
            return str(accounts[0]["id"])
        return self._cached(("account",), 3600, load)

    def account_summary(self) -> dict:
        def load():
            return self._get(f"/v3/accounts/{self.account_id()}/summary", what="account summary").get("account", {})
        return self._cached(("summary",), 60, load)

    def account_currency(self) -> str:
        return str(self.account_summary().get("currency") or "USD")

    def instruments(self) -> dict:
        """All instruments tradeable on this account, keyed by OANDA name (e.g. EUR_USD)."""
        def load():
            data = self._get(f"/v3/accounts/{self.account_id()}/instruments", what="instrument list")
            return {i["name"]: i for i in data.get("instruments", [])}
        return self._cached(("instruments",), 3600, load)

    def instrument_spec(self, pair: str) -> dict:
        name = pair.replace("/", "_")
        spec = self.instruments().get(name)
        if spec is None:
            raise OandaError(f"{name} is not tradable on this OANDA account.")
        return spec

    # ---------------------------------------------------------------- pricing
    def quotes(self, pairs, fresh: bool = False) -> dict:
        """Current bid/ask for several instruments in one request."""
        pairs = list(dict.fromkeys(pairs))
        out, missing = {}, []
        for p in pairs:
            cached = None if fresh else self.cache.get(("quote", p))
            if cached is not None:
                out[p] = cached
            else:
                missing.append(p)
        if missing:
            data = self._get(f"/v3/accounts/{self.account_id()}/pricing",
                             params={"instruments": ",".join(p.replace("/", "_") for p in missing)},
                             what="live quote")
            for item in data.get("prices", []):
                pair = item.get("instrument", "").replace("_", "/")
                bids, asks = item.get("bids") or [], item.get("asks") or []
                bid_raw = bids[0].get("price") if bids else item.get("closeoutBid")
                ask_raw = asks[0].get("price") if asks else item.get("closeoutAsk")
                if bid_raw is None or ask_raw is None:
                    continue
                bid, ask = float(bid_raw), float(ask_raw)
                if not (np.isfinite(bid) and np.isfinite(ask)) or ask < bid:
                    continue
                q = {"bid": bid, "ask": ask, "mid": (bid + ask) / 2, "time": item.get("time"),
                     "tradeable": item.get("tradeable", True)}
                self.cache.set(("quote", pair), q, 10)
                out[pair] = q
        return out

    def quote(self, pair: str, fresh: bool = False) -> dict:
        q = self.quotes([pair], fresh=fresh).get(pair)
        if q is None:
            raise OandaError(f"OANDA returned no valid bid/ask quote for {pair.replace('/', '_')}.")
        return q

    def conversion_rate(self, from_ccy: str, to_ccy: str) -> float:
        """How many ``to_ccy`` one unit of ``from_ccy`` is worth, from live mid prices."""
        if from_ccy == to_ccy:
            return 1.0
        available = self.instruments()
        direct, inverse = f"{from_ccy}_{to_ccy}", f"{to_ccy}_{from_ccy}"
        if direct in available:
            return self.quote(direct.replace("_", "/"))["mid"]
        if inverse in available:
            return 1.0 / self.quote(inverse.replace("_", "/"))["mid"]
        for via in ("USD", "EUR"):
            if via in (from_ccy, to_ccy):
                continue
            try:
                return self.conversion_rate(from_ccy, via) * self.conversion_rate(via, to_ccy)
            except OandaError:
                continue
        raise OandaError(f"No OANDA price is available to convert {from_ccy} to {to_ccy}.")

    # ---------------------------------------------------------------- candles
    def candles(self, pair: str, interval: str, count: int = 300, price: str = "MBA") -> pd.DataFrame:
        """Completed candles. Requests above 5,000 candles are paged backwards in time."""
        granularity = GRANULARITY.get(interval)
        if granularity is None:
            raise ValueError(f"Unsupported candle interval: {interval}")
        count = max(1, int(count))
        key = ("candles", pair, interval, count, price)

        def load():
            instrument = pair.replace("/", "_")
            path = f"/v3/accounts/{self.account_id()}/instruments/{instrument}/candles"
            frames, remaining, to_time = [], count + 1, None  # +1: the newest candle is usually still forming
            while remaining > 0:
                n = min(remaining, MAX_COUNT_PER_REQUEST)
                params = {"granularity": granularity, "count": n, "price": price}
                if to_time is not None:
                    params["to"] = to_time
                raw = self._get(path, params=params, what=f"{instrument} {granularity} candle request").get("candles", [])
                if not raw:
                    break
                frames.append(parse_candles(raw))
                to_time = raw[0]["time"]
                remaining -= len(raw)
                if len(raw) < n:
                    break  # no more history
            df = pd.concat(frames) if frames else pd.DataFrame()
            if df.empty:
                raise OandaError(f"OANDA returned no completed candles for {instrument} ({granularity}).")
            df = df[~df.index.duplicated(keep="last")].sort_index()
            return df.tail(count)
        return self._cached(key, 60, load)

    def candles_many(self, requests_list, max_workers: int = 6, progress=None) -> dict:
        """Fetch several (pair, interval, count, price) requests in parallel.

        Returns {request_tuple: DataFrame or Exception}. ``progress(done, total)``
        is called from the calling thread, so it is safe to update a UI from it.
        """
        results = {}
        total = len(requests_list)
        if total == 0:
            return results
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(self.candles, *req): req for req in requests_list}
            for done, fut in enumerate(as_completed(futures), 1):
                req = futures[fut]
                try:
                    results[req] = fut.result()
                except Exception as exc:  # reported per instrument by the caller
                    results[req] = exc
                if progress:
                    progress(done, total)
        return results
