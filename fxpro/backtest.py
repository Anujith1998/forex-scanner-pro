"""Historical simulation of the scanner and Gold rules.

* Signals come from the same functions the live scanners use (signals.py).
* With OANDA bid/ask candles, buys fill at the ask and are closed at the bid
  (sells the reverse), so the real historical spread is paid on every trade.
* When stop and target are both touched in one candle, the stop is assumed first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DEFAULT_SESSIONS, INTERVAL_DURATION
from .indicators import has_bid_ask
from .signals import (BUY, SELL, WAIT, FXRules, GoldRules, SignalFilters, fx_signal_frame,
                      gold_signal_frame, spread_too_wide)


def _cost_adjusted_trade(direction: str, entry: float, exit_price: float, risk_distance: float,
                         pip: float, spread_pips: float, slippage_per_side_pips: float,
                         commission_round_turn_pips: float) -> dict:
    sign = 1.0 if direction == BUY else -1.0
    gross_pips = sign * (exit_price - entry) / pip
    total_cost_pips = (max(0.0, spread_pips) + 2.0 * max(0.0, slippage_per_side_pips)
                       + max(0.0, commission_round_turn_pips))
    net_pips = gross_pips - total_cost_pips
    risk_pips = max(risk_distance / pip, 1e-12)
    return {"gross_pips": gross_pips, "cost_pips": total_cost_pips, "net_pips": net_pips,
            "net_R": net_pips / risk_pips}


def _summarize_backtest(trades: list[dict], risk_cash: float) -> dict:
    if not trades:
        return {"trades": 0, "win_rate": None, "profit_factor": None, "expectancy_R": None,
                "total_R": 0.0, "max_drawdown_R": 0.0, "estimated_pnl": 0.0,
                "avg_win_R": None, "avg_loss_R": None, "avg_spread_pips": None}
    net = np.array([float(t["net_R"]) for t in trades], dtype=float)
    wins, losses = net[net > 0], net[net < 0]
    gross_win, gross_loss = float(wins.sum()), abs(float(losses.sum()))
    equity = np.cumsum(net)
    peaks = np.maximum.accumulate(np.r_[0.0, equity])[1:]
    spreads = [t.get("spread_pips_at_entry") for t in trades if t.get("spread_pips_at_entry") is not None]
    return {
        "trades": int(len(net)),
        "win_rate": float((net > 0).mean() * 100.0),
        "profit_factor": gross_win / gross_loss if gross_loss > 1e-12 else (float("inf") if gross_win > 0 else None),
        "expectancy_R": float(net.mean()),
        "total_R": float(net.sum()),
        "max_drawdown_R": float((peaks - equity).max()),
        "estimated_pnl": float(net.sum() * risk_cash),
        "avg_win_R": float(wins.mean()) if len(wins) else None,
        "avg_loss_R": float(losses.mean()) if len(losses) else None,
        "avg_spread_pips": float(np.mean(spreads)) if spreads else None,
    }


def _price_arrays(frame: pd.DataFrame, use_ba: bool) -> dict:
    """Arrays a long position is closed on (bid) and a short is closed on (ask)."""
    a = {k: frame[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")}
    if use_ba:
        for side in ("bid", "ask"):
            for f in ("open", "high", "low", "close"):
                a[f"{side}_{f}"] = frame[f"{side}_{f}"].to_numpy(dtype=float)
    else:
        for side in ("bid", "ask"):
            for f in ("open", "high", "low", "close"):
                a[f"{side}_{f}"] = a[f]
    return a


def _simulate_exit(a: dict, start: int, end: int, direction: str, stop: float, target: float):
    """Walk candles from ``start`` to ``end`` (inclusive). Returns (exit_idx, exit_price, reason)."""
    side = "bid" if direction == BUY else "ask"
    op, hi, lo = a[f"{side}_open"], a[f"{side}_high"], a[f"{side}_low"]
    for j in range(start, end + 1):
        if direction == BUY:
            stop_hit, target_hit = lo[j] <= stop, hi[j] >= target
            if stop_hit:
                return j, min(op[j], stop), "STOP (both touched; conservative)" if target_hit else "STOP"
            if target_hit:
                return j, target, "TARGET"
        else:
            stop_hit, target_hit = hi[j] >= stop, lo[j] <= target
            if stop_hit:
                return j, max(op[j], stop), "STOP (both touched; conservative)" if target_hit else "STOP"
            if target_hit:
                return j, target, "TARGET"
    return end, a[f"{side}_close"][end], "TIME EXIT"


def backtest_fx_rules(raw: pd.DataFrame, pair: str, pip: float, interval: str = "15min",
                      rules: FXRules = FXRules(), htf_states: pd.DataFrame | None = None,
                      filters: SignalFilters = SignalFilters(), reward_risk: float = 2.0,
                      max_hold_bars: int = 48, assumed_spread_pips: float = 1.5,
                      slippage_per_side_pips: float = 0.2, commission_round_turn_pips: float = 0.0,
                      risk_cash: float = 10.0) -> dict:
    """Signal on a closed candle, enter at the next candle's open."""
    if raw is None or len(raw) < 260:
        raise ValueError("At least 260 completed candles are required (200 are used to warm up EMA200).")
    d = fx_signal_frame(raw, interval, rules, htf_states, filters)
    if len(d) < 30:
        raise ValueError("Not enough usable candles after indicator calculation.")
    use_ba = has_bid_ask(d)
    spread_cost = 0.0 if use_ba else assumed_spread_pips
    a = _price_arrays(d, use_ba)
    signals = d["signal"].to_numpy()
    atrs = d["ATR"].to_numpy(dtype=float)
    idx = d.index
    trades, skipped_spread, last_exit = [], 0, -1
    n = len(d)
    for i in range(n - 1):
        if i <= last_exit or signals[i] == WAIT:
            continue
        direction = signals[i]
        e = i + 1
        risk_distance = rules.stop_atr * atrs[i]
        entry = a["ask_open"][e] if direction == BUY else a["bid_open"][e]
        if not np.isfinite(entry) or risk_distance <= 0:
            continue
        spread_price = a["ask_open"][e] - a["bid_open"][e]
        if use_ba and spread_too_wide(spread_price, risk_distance, filters.max_spread_frac):
            skipped_spread += 1
            continue
        stop = entry - risk_distance if direction == BUY else entry + risk_distance
        target = entry + reward_risk * risk_distance if direction == BUY else entry - reward_risk * risk_distance
        end = min(n - 1, e + max(1, int(max_hold_bars)) - 1)
        exit_idx, exit_price, reason = _simulate_exit(a, e, end, direction, stop, target)
        cost = _cost_adjusted_trade(direction, entry, float(exit_price), risk_distance, pip,
                                    spread_cost, slippage_per_side_pips, commission_round_turn_pips)
        trades.append({
            "signal_time": idx[i], "entry_time": idx[e], "exit_time": idx[exit_idx], "pair": pair,
            "direction": direction, "entry": entry, "stop": stop, "target": target, "exit": float(exit_price),
            "exit_reason": reason, "risk_pips": risk_distance / pip,
            "spread_pips_at_entry": spread_price / pip if use_ba else None, **cost,
        })
        last_exit = exit_idx
    return {"trades": trades, "summary": _summarize_backtest(trades, risk_cash),
            "strategy": "FX scanner rules", "bid_ask": use_ba, "skipped_spread": skipped_spread,
            "first_tradable_time": d.index[min(len(d) - 1, int((d.bar_no < 200).sum()))]}


def backtest_gold_mtf(m15_raw: pd.DataFrame, h1_raw: pd.DataFrame, h4_raw: pd.DataFrame,
                      pip: float, price_increment: float, rules: GoldRules = GoldRules(),
                      sessions: tuple = DEFAULT_SESSIONS, max_spread_frac: float | None = 0.25,
                      reward_risk: float = 2.0, max_hold_bars: int = 64, max_entry_wait_bars: int = 8,
                      assumed_spread_pips: float = 20.0, slippage_per_side_pips: float = 2.0,
                      commission_round_turn_pips: float = 0.0, risk_cash: float = 10.0) -> dict:
    """Gold specialist: completed H1/H4 trend + M15 stop-entry trigger."""
    if min(len(m15_raw), len(h1_raw), len(h4_raw)) < 260:
        raise ValueError("Gold backtest needs at least 260 completed candles on M15, H1 and H4.")
    d = gold_signal_frame(m15_raw, h1_raw, h4_raw, price_increment, rules, sessions)
    use_ba = has_bid_ask(d)
    spread_cost = 0.0 if use_ba else assumed_spread_pips
    a = _price_arrays(d, use_ba)
    signals = d["signal"].to_numpy()
    triggers = d["trigger"].to_numpy(dtype=float)
    stops = d["stop"].to_numpy(dtype=float)
    idx = d.index
    n = len(d)
    trades, skipped_spread, last_exit = [], 0, -1
    for i in range(n - 2):
        if i <= last_exit or signals[i] == WAIT:
            continue
        direction, trigger, stop = signals[i], triggers[i], stops[i]
        # Wait for the stop-entry trigger. A gap through it fills at the worse open.
        trigger_idx = entry = None
        wait_end = min(n - 1, i + max(1, int(max_entry_wait_bars)))
        for j in range(i + 1, wait_end + 1):
            if direction == BUY and a["ask_high"][j] >= trigger:
                trigger_idx, entry = j, max(trigger, a["ask_open"][j])
                break
            if direction == SELL and a["bid_low"][j] <= trigger:
                trigger_idx, entry = j, min(trigger, a["bid_open"][j])
                break
        if trigger_idx is None:
            continue
        risk = entry - stop if direction == BUY else stop - entry  # gaps enlarge the risk
        if risk <= 0:
            continue
        spread_price = a["ask_open"][trigger_idx] - a["bid_open"][trigger_idx]
        if use_ba and spread_too_wide(spread_price, risk, max_spread_frac):
            skipped_spread += 1
            continue
        target = entry + reward_risk * risk if direction == BUY else entry - reward_risk * risk
        end = min(n - 1, trigger_idx + max(1, int(max_hold_bars)) - 1)
        exit_idx, exit_price, reason = _simulate_exit(a, trigger_idx, end, direction, stop, target)
        cost = _cost_adjusted_trade(direction, float(entry), float(exit_price), float(risk), pip,
                                    spread_cost, slippage_per_side_pips, commission_round_turn_pips)
        trades.append({
            "signal_time": idx[i], "entry_time": idx[trigger_idx], "exit_time": idx[exit_idx], "pair": "XAU/USD",
            "direction": direction, "entry": float(entry), "stop": float(stop), "target": float(target),
            "exit": float(exit_price), "exit_reason": reason, "risk_pips": risk / pip,
            "spread_pips_at_entry": spread_price / pip if use_ba else None, **cost,
        })
        last_exit = exit_idx
    return {"trades": trades, "summary": _summarize_backtest(trades, risk_cash),
            "strategy": "Gold MTF specialist rules", "bid_ask": use_ba, "skipped_spread": skipped_spread}


def split_backtest_results(result: dict, holdout_fraction: float = 0.30, risk_cash: float = 10.0) -> dict:
    """Chronological holdout: the most recent trades are reported separately."""
    trades = result.get("trades", [])
    if not trades:
        empty = _summarize_backtest([], risk_cash)
        return {"all": result["summary"], "development": empty, "holdout": empty, "cutoff": None}
    times = sorted(pd.Timestamp(t["signal_time"]) for t in trades)
    if len(times) == 1:
        cutoff = times[0]
    else:
        cut_index = min(max(1, int(len(times) * (1.0 - holdout_fraction))), len(times) - 1)
        cutoff = times[cut_index]
    dev = [t for t in trades if pd.Timestamp(t["signal_time"]) < cutoff]
    test = [t for t in trades if pd.Timestamp(t["signal_time"]) >= cutoff]
    return {"all": result["summary"], "development": _summarize_backtest(dev, risk_cash),
            "holdout": _summarize_backtest(test, risk_cash), "cutoff": cutoff}


def htf_count_for(ltf_bars: int, ltf_interval: str, htf_interval: str, warmup: int = 260) -> int:
    """How many higher-timeframe candles cover the same period plus EMA warm-up."""
    ratio = INTERVAL_DURATION[ltf_interval] / INTERVAL_DURATION[htf_interval]
    # x1.5 because weekends make calendar time longer than candle time
    return int(np.ceil(ltf_bars * ratio * 1.5)) + warmup
