"""Market hours and trading-session helpers."""
from __future__ import annotations

from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import SESSIONS

NY = ZoneInfo("America/New_York")


def is_market_open(ts) -> bool:
    """Spot FX/Gold trade from Sunday 17:00 to Friday 17:00 New York time."""
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    ny = t.tz_convert(NY)
    wd, hour = ny.weekday(), ny.hour  # Monday=0
    if wd == 5:  # Saturday
        return False
    if wd == 4 and hour >= 17:  # Friday after the close
        return False
    if wd == 6 and hour < 17:  # Sunday before the open
        return False
    return True


def future_bar_times(last_start, step: timedelta, n: int) -> list:
    """Start times of the next ``n`` candles, skipping the weekend closure."""
    out, t = [], pd.Timestamp(last_start)
    guard = 0
    while len(out) < n and guard < n * 400:
        t = t + step
        guard += 1
        if is_market_open(t):
            out.append(t)
    return out


def in_sessions(times, session_names) -> np.ndarray:
    """Boolean array: is each UTC timestamp inside any of the named sessions?"""
    idx = pd.DatetimeIndex(times)
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    if not session_names:
        return np.ones(len(idx), dtype=bool)
    ok = np.zeros(len(idx), dtype=bool)
    for name in session_names:
        tz, start_h, end_h = SESSIONS[name]
        local = idx.tz_convert(ZoneInfo(tz))
        minutes = local.hour * 60 + local.minute
        weekday = local.weekday < 5
        ok |= np.asarray(weekday & (minutes >= start_h * 60) & (minutes < end_h * 60))
    return ok


def session_label(session_names) -> str:
    if not session_names:
        return "any time"
    return " + ".join(session_names)
