"""ATR-scaled scenario projection, validated with the same model it plots."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import EMA_WARMUP_BARS
from .indicators import indicators

BAND_WIDTH_ATR = 0.60
DRIFT_LOOKBACK = 8


def _drifts(d: pd.DataFrame) -> np.ndarray:
    """Projected drift per candle for every row, using only data up to that row.

    Blend of the recent average move and the EMA20/EMA50 slope, capped at
    +/-0.25 ATR so one large candle is not extrapolated indefinitely.
    """
    close = d.close
    recent = close.pct_change().rolling(DRIFT_LOOKBACK, min_periods=1).mean() * close
    ema_drift = (d.EMA20 - d.EMA50) / 20.0
    drift = 0.65 * recent.fillna(0.0) + 0.35 * ema_drift
    cap = 0.25 * d.ATR
    return np.clip(drift.to_numpy(dtype=float), -cap.to_numpy(dtype=float), cap.to_numpy(dtype=float))


def projection_model(raw: pd.DataFrame, horizon: int = 12, max_origins: int = 1000) -> dict:
    """Central projection + scenario band, plus a walk-forward check of the *same* model.

    For each past candle (after EMA warm-up) the model makes the forecast it would
    have made then, and we check (a) whether the direction was right after
    ``horizon`` candles and (b) whether price ended inside the band. The
    "always predict the more common direction" baseline shows whether the hit
    rate is better than doing nothing clever.
    """
    if raw is None or len(raw) < EMA_WARMUP_BARS + 20:
        raise ValueError(f"At least {EMA_WARMUP_BARS + 20} completed candles are required.")
    d = indicators(raw)
    if len(d) < 30:
        raise ValueError("Not enough clean indicator history to build a projection.")
    drifts = _drifts(d)
    last = d.iloc[-1]
    price, atr = float(last.close), float(last.ATR)
    if not np.isfinite(atr) or atr <= 0:
        raise ValueError("ATR is unavailable for this instrument/timeframe.")
    drift = float(drifts[-1])
    steps = np.arange(1, horizon + 1, dtype=float)
    center = price + drift * steps
    spread = BAND_WIDTH_ATR * atr * np.sqrt(steps)

    closes = d.close.to_numpy(dtype=float)
    atrs = d.ATR.to_numpy(dtype=float)
    bar_no = d.bar_no.to_numpy()
    n = len(d)
    warm = bar_no >= EMA_WARMUP_BARS
    first_warm = int(np.argmax(warm)) if warm.any() else n
    start = max(first_warm, n - horizon - max_origins)  # only score forecasts made after EMA200 warm-up
    hits, inside, ups, samples, moves = 0, 0, 0, 0, []
    width_h = BAND_WIDTH_ATR * np.sqrt(horizon)
    for i in range(start, n - horizon):
        future = closes[i + horizon] - closes[i]
        if abs(future) <= 1e-12 or drifts[i] == 0:
            continue
        samples += 1
        ups += future > 0
        hits += (drifts[i] > 0) == (future > 0)
        projected = closes[i] + drifts[i] * horizon
        inside += abs(closes[i + horizon] - projected) <= width_h * atrs[i]
        moves.append(abs(future))
    hit_rate = hits / samples * 100 if samples else None
    baseline = max(ups, samples - ups) / samples * 100 if samples else None
    return {
        "price": price, "atr": atr, "drift": drift, "center": center,
        "upper": center + spread, "lower": center - spread, "horizon": horizon,
        "hit_rate": hit_rate, "baseline_rate": baseline, "samples": samples,
        "band_coverage": inside / samples * 100 if samples else None,
        "eval_horizon": horizon, "mean_abs_move": float(np.mean(moves)) if moves else None,
        "history": d.tail(120),
    }
