"""Run the FX scanner over many pairs (used by the app and the alert worker)."""
from __future__ import annotations

import pandas as pd

from .config import HTF_FOR
from .news import news_block
from .risk import pip_size, split_pair, units_for_risk, units_precision
from .signals import (BUY, SELL, FXRules, SignalFilters, block_setup, latest_fx_setup, spread_too_wide,
                      trend_states)


def scan_pairs(client, pairs, interval: str, rules: FXRules = FXRules(), filters: SignalFilters = SignalFilters(),
               count: int = 300, news_events=None, news_before_min: int = 30, news_after_min: int = 30,
               progress=None, max_workers: int = 6):
    """Returns (results, errors). Results are sorted: tradeable setups first, then by score."""
    htf = HTF_FOR.get(interval)
    reqs = [(p, interval, count, "MBA") for p in pairs]
    if filters.require_htf and htf:
        reqs += [(p, htf, 300, "M") for p in pairs]
    data = client.candles_many(reqs, max_workers=max_workers, progress=progress)

    results, errors = [], []
    for p in pairs:
        raw = data.get((p, interval, count, "MBA"))
        if isinstance(raw, Exception) or raw is None:
            errors.append(f"{p}: {raw}")
            continue
        htf_states = None
        if filters.require_htf and htf:
            htf_raw = data.get((p, htf, 300, "M"))
            if isinstance(htf_raw, Exception):
                errors.append(f"{p}: higher-timeframe data unavailable ({htf_raw})")
            else:
                htf_states = trend_states(htf_raw, htf)
        try:
            item = latest_fx_setup(p, raw, interval, pip_size(p), rules, htf_states, filters)
        except Exception as exc:
            errors.append(f"{p}: {exc}")
            continue
        if item is None:
            errors.append(f"{p}: not enough candle history returned")
            continue
        item["Spread_pips"] = None
        results.append(item)

    # Live filters on the setups that passed the candle rules.
    actionable = [r for r in results if r["Signal"] in (BUY, SELL)]
    if actionable:
        try:
            quotes = client.quotes([r["Pair"] for r in actionable], fresh=True)
        except Exception as exc:
            quotes = {}
            errors.append(f"Live spread check unavailable: {exc}")
        for r in actionable:
            q = quotes.get(r["Pair"])
            if q is None:
                continue
            spread = q["ask"] - q["bid"]
            r["Spread_pips"] = spread / pip_size(r["Pair"])
            if spread_too_wide(spread, rules.stop_atr * r["ATR"], filters.max_spread_frac):
                block_setup(r, f"Spread {r['Spread_pips']:.1f} pips is over {filters.max_spread_frac:.0%} of the stop")
        if news_events:
            now = pd.Timestamp.now(tz="UTC")
            for r in actionable:
                if r["Signal"] not in (BUY, SELL):
                    continue
                ev = news_block(r["Pair"], now, news_events, news_before_min, news_after_min)
                if ev is not None:
                    block_setup(r, f"News: {ev.currency} {ev.name} at {ev.time:%H:%M} UTC")

    results.sort(key=lambda x: (x["Signal"] != "WAIT", x["Score"]), reverse=True)
    return results, errors


def suggest_units(client, pair: str, stop_distance_price: float, risk_cash: float, account_ccy: str):
    """(units, quote->account conversion, instrument spec) for a planned risk amount."""
    spec = None
    try:
        spec = client.instrument_spec(pair)
    except Exception:
        spec = None
    _, quote_ccy = split_pair(pair)
    conv = client.conversion_rate(quote_ccy, account_ccy)
    units = units_for_risk(risk_cash, stop_distance_price, conv, units_precision(spec))
    return units, conv, spec
