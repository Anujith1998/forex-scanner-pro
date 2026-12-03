"""Signal rules shared by the live scanners and the backtester.

Every rule is computed for every candle in one vectorised frame. The live
scanner reads the last row; the backtester walks through all rows. Because both
use the same function, a backtest always tests exactly what the scanner shows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (DEFAULT_SESSIONS, EMA_WARMUP_BARS, INTERVAL_DURATION, INTRADAY_INTERVALS)
from .indicators import indicators
from .market import in_sessions

WAIT, BUY, SELL = "WAIT", "BUY", "SELL"


# --------------------------------------------------------------------------- rules
@dataclass(frozen=True)
class FXRules:
    rsi_long: tuple = (48.0, 68.0)
    rsi_short: tuple = (32.0, 52.0)
    # Pullback zone: distance from EMA20 measured in ATRs, so it means the same
    # thing on a 15-minute chart as on a daily chart.
    pullback_long_atr: tuple = (-0.3, 0.8)
    pullback_short_atr: tuple = (-0.8, 0.3)
    stop_atr: float = 1.5
    target1_r: float = 2.0
    target2_r: float = 3.0


@dataclass(frozen=True)
class SignalFilters:
    require_htf: bool = True
    sessions: tuple = DEFAULT_SESSIONS
    max_spread_frac: float | None = 0.25  # largest spread allowed, as a share of the stop distance


@dataclass(frozen=True)
class GoldRules:
    rsi_buy: tuple = (48.0, 66.0)
    rsi_sell: tuple = (34.0, 52.0)
    pullback_buy_atr: tuple = (-0.15, 0.55)
    pullback_sell_atr: tuple = (-0.55, 0.15)
    structure_bars: int = 10
    stop_buffer_atr: float = 0.15
    atr_window: int = 100
    atr_min_periods: int = 30
    atr_q_low: float = 0.10
    atr_q_high: float = 0.95
    max_range_atr: float = 2.5
    target1_r: float = 2.0
    target2_r: float = 3.0


# --------------------------------------------------------------- trend helpers
def _utc_ns(values) -> pd.Series:
    s = pd.Series(pd.to_datetime(values, utc=True))
    return s.astype("datetime64[ns, UTC]")


def trend_states(raw: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Trend of each completed higher-timeframe candle, stamped with the time it became known."""
    if raw is None or len(raw) < 30:
        return pd.DataFrame({"available_at": _utc_ns([]), "trend": pd.Series([], dtype=object)})
    d = indicators(raw)
    if d.empty:
        return pd.DataFrame({"available_at": _utc_ns([]), "trend": pd.Series([], dtype=object)})
    slope = d.EMA50 - d.EMA50.shift(5)
    buy = (d.close > d.EMA50) & (d.EMA50 > d.EMA200) & (d.EMA20 > d.EMA50) & (slope > 0)
    sell = (d.close < d.EMA50) & (d.EMA50 < d.EMA200) & (d.EMA20 < d.EMA50) & (slope < 0)
    state = np.where(buy, BUY, np.where(sell, SELL, "NEUTRAL"))
    state = np.where(d.bar_no.to_numpy() >= EMA_WARMUP_BARS, state, "NEUTRAL")
    out = pd.DataFrame({
        "available_at": _utc_ns(d.index + INTERVAL_DURATION[interval]).to_numpy(),
        "trend": state,
    })
    out["available_at"] = out["available_at"].astype("datetime64[ns, UTC]")
    return out.sort_values("available_at").reset_index(drop=True)


def attach_trend(frame: pd.DataFrame, interval: str, states: pd.DataFrame | None, col: str) -> pd.DataFrame:
    """Add the latest higher-timeframe trend that was known when each candle closed."""
    out = frame.copy()
    if states is None or states.empty or out.empty:
        out[col] = np.nan
        return out
    left = pd.DataFrame({
        "pos": np.arange(len(out)),
        "available_at": _utc_ns(out.index + INTERVAL_DURATION[interval]).to_numpy(),
    })
    left["available_at"] = left["available_at"].astype("datetime64[ns, UTC]")
    right = states.rename(columns={"trend": col})[["available_at", col]]
    merged = pd.merge_asof(left.sort_values("available_at"), right, on="available_at", direction="backward")
    merged = merged.sort_values("pos")
    out[col] = merged[col].to_numpy()
    return out


def latest_trend(raw: pd.DataFrame, interval: str) -> str:
    states = trend_states(raw, interval)
    return str(states["trend"].iloc[-1]) if not states.empty else "NEUTRAL"


# ---------------------------------------------------------------- FX signals
def fx_signal_frame(raw: pd.DataFrame, interval: str, rules: FXRules = FXRules(),
                    htf_states: pd.DataFrame | None = None,
                    filters: SignalFilters = SignalFilters()) -> pd.DataFrame:
    """Scanner rules evaluated on every completed candle."""
    d = indicators(raw)
    if d.empty:
        return d
    price, atr, rsi = d.close, d.ATR, d.RSI
    up = (price > d.EMA50) & (d.EMA50 > d.EMA200) & (d.EMA20 > d.EMA50)
    down = (price < d.EMA50) & (d.EMA50 < d.EMA200) & (d.EMA20 < d.EMA50)
    bull = d.MACD > d.MACD_SIGNAL
    bear = d.MACD < d.MACD_SIGNAL
    dist = (price - d.EMA20) / atr
    near_long = dist.between(*rules.pullback_long_atr)
    near_short = dist.between(*rules.pullback_short_atr)
    bo_long = price > d.PRIOR20_HIGH
    bo_short = price < d.PRIOR20_LOW
    warm = d.bar_no >= EMA_WARMUP_BARS

    long_setup = up & rsi.between(*rules.rsi_long) & bull & (near_long | bo_long) & warm
    short_setup = down & rsi.between(*rules.rsi_short) & bear & (near_short | bo_short) & warm

    calm = (atr / price) < 0.012
    score_buy = (30 * up + np.where(rsi.between(50, 65), 20, np.where(rsi.between(45, 70), 10, 0))
                 + 15 * bull + 15 * near_long + 20 * bo_long + 5 * calm).clip(upper=100)
    score_sell = (30 * down + np.where(rsi.between(35, 50), 20, np.where(rsi.between(30, 55), 10, 0))
                  + 15 * bear + 15 * near_short + 20 * bo_short + 5 * calm).clip(upper=100)

    base = np.where(long_setup, BUY, np.where(short_setup, SELL, WAIT))
    d["base_signal"] = base
    d["score_buy"] = score_buy.astype(int)
    d["score_sell"] = score_sell.astype(int)
    d["score"] = np.where(base == BUY, d.score_buy, np.where(base == SELL, d.score_sell,
                                                               np.maximum(d.score_buy, d.score_sell)))
    d["setup"] = np.select(
        [base == BUY, base == SELL, up, down],
        [np.where(near_long, "Price pulled back during an upward trend", "Price moved above recent highs"),
         np.where(near_short, "Price pulled back during a downward trend", "Price moved below recent lows"),
         "Price is generally rising — waiting for a good entry",
         "Price is generally falling — waiting for a good entry"],
        default="No confirmed setup",
    )

    # Higher-timeframe trend filter
    if htf_states is not None:
        d = attach_trend(d, interval, htf_states, "htf_trend")
    else:
        d["htf_trend"] = np.nan
    # Session filter (intraday only), checked at the moment the candle closes
    if interval in INTRADAY_INTERVALS and filters.sessions:
        d["session_ok"] = in_sessions(d.index + INTERVAL_DURATION[interval], filters.sessions)
    else:
        d["session_ok"] = True

    blocked = []
    htf_col = d["htf_trend"].to_numpy()
    sess = d["session_ok"].to_numpy()
    for b, h, s in zip(base, htf_col, sess):
        reasons = []
        if b != WAIT:
            if filters.require_htf:
                if htf_states is None or not isinstance(h, str):
                    reasons.append("Higher-timeframe data unavailable")
                elif h != b:
                    reasons.append(f"Higher timeframe is {h}")
            if not s:
                reasons.append("Outside selected trading sessions")
        blocked.append("; ".join(reasons))
    d["blocked_by"] = blocked
    d["signal"] = np.where((base != WAIT) & (d["blocked_by"] == ""), base, WAIT)
    d["grade"] = np.where((d["signal"] != WAIT) & (d["score"] >= 80), "A",
                          np.where(d["score"] >= 60, "B", np.where(d["score"] >= 40, "C", "D")))
    return d


def fx_levels(direction: str, entry: float, atr: float, rules: FXRules = FXRules()):
    dist = rules.stop_atr * atr
    if direction == BUY:
        return entry - dist, entry + rules.target1_r * dist, entry + rules.target2_r * dist
    if direction == SELL:
        return entry + dist, entry - rules.target1_r * dist, entry - rules.target2_r * dist
    return np.nan, np.nan, np.nan


def latest_fx_setup(pair: str, raw: pd.DataFrame, interval: str, pip: float,
                    rules: FXRules = FXRules(), htf_states: pd.DataFrame | None = None,
                    filters: SignalFilters = SignalFilters()) -> dict | None:
    """The scanner result for the most recent completed candle."""
    if raw is None or len(raw) < EMA_WARMUP_BARS + 10:
        return None
    d = fx_signal_frame(raw, interval, rules, htf_states, filters)
    if len(d) < 3:
        return None
    row = d.iloc[-1]
    price, atr = float(row.close), float(row.ATR)
    base = str(row.base_signal)
    stop, t1, t2 = fx_levels(base, price, atr, rules)
    entry = price if base != WAIT else np.nan
    htf = row.htf_trend if isinstance(row.htf_trend, str) else "N/A"
    return {
        "Pair": pair, "Signal": str(row.signal), "Base_signal": base, "Blocked_by": str(row.blocked_by),
        "Grade": str(row.grade), "Score": int(row.score), "Setup": str(row.setup), "HTF_trend": htf,
        "Price": price, "Pressure": float(row.RSI), "ATR": atr, "Typical_move_pips": atr / pip,
        "Entry": entry, "Stop": stop, "Target_1": t1, "Target_2": t2,
        "Risk_pips": rules.stop_atr * atr / pip, "Time": d.index[-1], "Interval": interval,
        "Chart": d[["close", "EMA20", "EMA50", "EMA200"]].tail(120),
        "Raw": raw.tail(300).copy(),
    }


def block_setup(setup: dict, reason: str) -> dict:
    """Turn a BUY/SELL into WAIT and record why (used for live spread/news filters)."""
    if setup.get("Signal") in (BUY, SELL):
        setup["Signal"] = WAIT
        if setup.get("Grade") == "A":
            setup["Grade"] = "B"
    existing = setup.get("Blocked_by") or ""
    setup["Blocked_by"] = f"{existing}; {reason}" if existing else reason
    return setup


def spread_too_wide(spread_price: float, risk_distance: float, max_frac: float | None) -> bool:
    if max_frac is None or not np.isfinite(spread_price) or risk_distance <= 0:
        return False
    return spread_price > max_frac * risk_distance


# --------------------------------------------------------------- Gold signals
def gold_signal_frame(m15_raw: pd.DataFrame, h1_raw: pd.DataFrame, h4_raw: pd.DataFrame,
                      price_increment: float, rules: GoldRules = GoldRules(),
                      sessions: tuple = DEFAULT_SESSIONS) -> pd.DataFrame:
    """Gold specialist: H4 + H1 trend agreement, then an M15 pullback/rejection trigger."""
    d = indicators(m15_raw)
    if d.empty:
        return d
    d = attach_trend(d, "15min", trend_states(h1_raw, "1hour"), "h1_trend")
    d = attach_trend(d, "15min", trend_states(h4_raw, "4hour"), "h4_trend")
    h1 = d["h1_trend"].astype(object).where(d["h1_trend"].notna(), "NEUTRAL")
    h4 = d["h4_trend"].astype(object).where(d["h4_trend"].notna(), "NEUTRAL")
    d["h1_trend"], d["h4_trend"] = h1, h4
    agree = (h1 == h4) & h1.isin([BUY, SELL])
    direction = np.where(agree, h1, WAIT)

    atr, rsi = d.ATR, d.RSI
    hist = d.MACD - d.MACD_SIGNAL
    macd_up = (hist > hist.shift(1)) & (d.MACD > d.MACD_SIGNAL)
    macd_down = (hist < hist.shift(1)) & (d.MACD < d.MACD_SIGNAL)
    dist = (d.close - d.EMA20) / atr
    pull_buy = dist.between(*rules.pullback_buy_atr)
    pull_sell = dist.between(*rules.pullback_sell_atr)
    body = (d.close - d.open).abs()
    lower_wick = np.minimum(d.open, d.close) - d.low
    upper_wick = d.high - np.maximum(d.open, d.close)
    wick_need = np.maximum(body * 0.5, atr * 0.05)
    bull_rej = (d.close > d.open) & (lower_wick >= wick_need)
    bear_rej = (d.close < d.open) & (upper_wick >= wick_need)
    atr_lo = atr.rolling(rules.atr_window, min_periods=rules.atr_min_periods).quantile(rules.atr_q_low)
    atr_hi = atr.rolling(rules.atr_window, min_periods=rules.atr_min_periods).quantile(rules.atr_q_high)
    vol_ok = (atr >= atr_lo) & (atr <= atr_hi) & ((d.high - d.low) <= rules.max_range_atr * atr)
    rsi_buy = rsi.between(*rules.rsi_buy)
    rsi_sell = rsi.between(*rules.rsi_sell)

    tick = max(float(price_increment), 1e-8)
    struct_low = d.low.rolling(rules.structure_bars, min_periods=1).min()
    struct_high = d.high.rolling(rules.structure_bars, min_periods=1).max()
    is_buy, is_sell = direction == BUY, direction == SELL
    trigger = np.where(is_buy, d.high + tick, np.where(is_sell, d.low - tick, np.nan))
    stop = np.where(is_buy, struct_low - rules.stop_buffer_atr * atr,
                    np.where(is_sell, struct_high + rules.stop_buffer_atr * atr, np.nan))
    valid_risk = np.where(is_buy, stop < trigger, np.where(is_sell, stop > trigger, False))

    c_rsi = np.where(is_buy, rsi_buy, np.where(is_sell, rsi_sell, False))
    c_macd = np.where(is_buy, macd_up, np.where(is_sell, macd_down, False))
    c_pull = np.where(is_buy, pull_buy, np.where(is_sell, pull_sell, False))
    c_rej = np.where(is_buy, bull_rej, np.where(is_sell, bear_rej, False))
    checks = c_rsi & c_macd & c_pull & c_rej
    warm = (d.bar_no >= EMA_WARMUP_BARS).to_numpy()

    d["direction"] = direction
    d["c_trend"], d["c_rsi"], d["c_macd"], d["c_pull"], d["c_rej"] = agree, c_rsi, c_macd, c_pull, c_rej
    d["vol_ok"] = vol_ok.fillna(False).astype(bool)
    d["trigger"], d["stop"] = trigger, stop
    # Score = how many rules agree. A signal needs every rule, so a live signal
    # always scores 100; the score is mainly useful for seeing how close a WAIT is.
    d["score"] = (35 * agree + 15 * (c_rsi.astype(int) + c_macd.astype(int) + c_pull.astype(int) + c_rej.astype(int))
                  + 5 * d["vol_ok"]).astype(int)
    base = np.where((direction != WAIT) & checks & d["vol_ok"].to_numpy() & valid_risk & warm, direction, WAIT)
    d["base_signal"] = base
    d["session_ok"] = in_sessions(d.index + INTERVAL_DURATION["15min"], sessions) if sessions else True
    d["blocked_by"] = np.where((base != WAIT) & ~d["session_ok"].to_numpy(), "Outside selected trading sessions", "")
    d["signal"] = np.where((base != WAIT) & (d["blocked_by"] == ""), base, WAIT)
    return d


def latest_gold_setup(m15_raw, h1_raw, h4_raw, gold_pip: float, price_increment: float = 0.001,
                      rules: GoldRules = GoldRules(), sessions: tuple = DEFAULT_SESSIONS) -> dict:
    for label, frame in [("M15", m15_raw), ("H1", h1_raw), ("H4", h4_raw)]:
        if frame is None or len(frame) < EMA_WARMUP_BARS + 20:
            raise ValueError(f"Gold {label} data needs at least {EMA_WARMUP_BARS + 20} completed candles; "
                             f"received {0 if frame is None else len(frame)}.")
    d = gold_signal_frame(m15_raw, h1_raw, h4_raw, price_increment, rules, sessions)
    if len(d) < 25:
        raise ValueError("Not enough clean 15-minute Gold history after indicator calculation.")
    row = d.iloc[-1]
    atr = float(row.ATR)
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("Gold ATR could not be calculated.")
    direction = str(row.direction)
    notes = ["H4 and H1 trend agree" if row.c_trend else "H4 and H1 trend do not agree"]
    if direction == BUY:
        if row.c_rsi: notes.append("M15 RSI supports buying pressure")
        if row.c_macd: notes.append("M15 MACD momentum is improving upward")
        if row.c_pull: notes.append("Price is near the M15 EMA20 pullback area")
        if row.c_rej: notes.append("M15 candle shows bullish rejection")
    elif direction == SELL:
        if row.c_rsi: notes.append("M15 RSI supports selling pressure")
        if row.c_macd: notes.append("M15 MACD momentum is improving downward")
        if row.c_pull: notes.append("Price is near the M15 EMA20 pullback area")
        if row.c_rej: notes.append("M15 candle shows bearish rejection")
    notes.append("Recent Gold volatility is within the model's normal range" if row.vol_ok
                 else "Volatility filter blocked this setup")
    if row.blocked_by:
        notes.append(str(row.blocked_by))

    signal = str(row.signal)
    base = str(row.base_signal)
    entry = float(row.trigger) if base != WAIT else np.nan
    stop = float(row.stop) if base != WAIT else np.nan
    if base == BUY:
        risk = entry - stop
        t1, t2 = entry + rules.target1_r * risk, entry + rules.target2_r * risk
    elif base == SELL:
        risk = stop - entry
        t1, t2 = entry - rules.target1_r * risk, entry - rules.target2_r * risk
    else:
        risk = t1 = t2 = np.nan
    return {
        "Signal": signal, "Base_signal": base, "Blocked_by": str(row.blocked_by), "Score": int(row.score),
        "H1 trend": str(row.h1_trend), "H4 trend": str(row.h4_trend),
        "Price": float(row.close), "RSI": float(row.RSI), "ATR": atr, "ATR_pips": atr / gold_pip,
        "Entry": entry, "Stop": stop, "Target_1": t1, "Target_2": t2,
        "Risk_pips": risk / gold_pip if np.isfinite(risk) else np.nan,
        "Resistance": float(row.PRIOR20_HIGH), "Support": float(row.PRIOR20_LOW),
        "Candle_time": d.index[-1], "Notes": notes, "Chart": m15_raw.tail(120).copy(),
        "EMA20": float(row.EMA20), "Volatility_ok": bool(row.vol_ok),
    }
