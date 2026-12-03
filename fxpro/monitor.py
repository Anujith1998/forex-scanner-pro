"""Live trade monitoring shared by the app's tracker and the alert worker."""
from __future__ import annotations

import numpy as np

WATCHING_STATUSES = ("WATCHING", "ENTRY_REACHED")


def get_entry_proximity(direction, live_price, planned_entry, pip, zone_pips):
    """Distance-to-entry meter. The percentage is proximity, never a win probability."""
    distance = abs(float(live_price) - float(planned_entry)) / max(float(pip), 1e-12)
    zone = max(float(zone_pips), 0.1)
    pct = float(np.clip(100.0 * (1.0 - distance / zone), 0, 100))
    crossed = (direction == "BUY" and live_price > planned_entry) or (direction == "SELL" and live_price < planned_entry)
    if distance <= 0.2:
        label = "At planned entry"
    elif crossed:
        label = "Entry level passed — review; do not chase"
    elif pct >= 75:
        label = "Almost at entry"
    elif pct >= 35:
        label = "Approaching entry"
    else:
        label = "Waiting for price"
    return label, pct, distance


def entry_side_price(direction: str, quote: dict) -> float:
    """Price you would pay to open: ask for a buy, bid for a sell."""
    return float(quote["ask"] if direction == "BUY" else quote["bid"])


def exit_side_price(direction: str, quote: dict) -> float:
    """Price an open trade would close at: bid for a buy, ask for a sell."""
    return float(quote["bid"] if direction == "BUY" else quote["ask"])


def gold_entry_proximity(signal: str, live_price: float, trigger: float, atr: float, gold_pip: float):
    """Distance to a stop-entry trigger; percentage is not a probability of profit."""
    if signal not in ("BUY", "SELL") or not np.isfinite(trigger) or atr <= 0:
        return "No active entry", 0.0, np.nan
    distance = trigger - live_price if signal == "BUY" else live_price - trigger
    if distance <= 0:
        return "Trigger passed — recheck; do not chase", 100.0, distance / gold_pip
    proximity = max(0.0, min(99.0, (1.0 - distance / (2.0 * atr)) * 100.0))
    label = "Almost at entry" if proximity >= 75 else "Approaching entry" if proximity >= 35 else "Waiting for price"
    return label, proximity, distance / gold_pip


def evaluate_trade(trade: dict, quote: dict) -> dict:
    """What the live quote means for a saved trade.

    Returns {"events": [(kind, message)], "new_status": str | None, ...}. Event
    kinds: near_entry, entry_reached, stop_touched, target_touched.
    """
    t = trade
    events, new_status, info = [], None, {}
    name = f"#{t['id']} {t['pair']} {t['direction']}"
    if t["status"] in WATCHING_STATUSES:
        px = entry_side_price(t["direction"], quote)
        label, pct, dist = get_entry_proximity(t["direction"], px, t["planned_entry"], t["pip_size"], t["entry_zone_pips"])
        info.update(label=label, pct=pct, distance_pips=dist, price=px)
        reached = label in ("At planned entry", "Entry level passed — review; do not chase")
        if reached:
            events.append(("entry_reached", f"{name}: price {px} reached the planned entry {t['planned_entry']}. "
                                            "Re-check the setup before acting; do not chase."))
            if t["status"] == "WATCHING":
                new_status = "ENTRY_REACHED"
        elif pct >= 75:
            events.append(("near_entry", f"{name}: price {px} is {dist:.1f} pips from the planned entry {t['planned_entry']}."))
    elif t["status"] == "OPEN" and t.get("actual_entry") is not None:
        px = exit_side_price(t["direction"], quote)
        info["price"] = px
        stop, target = t.get("stop"), t.get("target")
        buy = t["direction"] == "BUY"
        if stop is not None and ((buy and px <= float(stop)) or (not buy and px >= float(stop))):
            events.append(("stop_touched", f"{name}: live price {px} is at or beyond the stop-loss {stop}. "
                                           "Check your broker position; this app does not close trades."))
        elif target is not None and ((buy and px >= float(target)) or (not buy and px <= float(target))):
            events.append(("target_touched", f"{name}: live price {px} is at or beyond the take-profit {target}. "
                                             "Check your broker position; this app does not close trades."))
    return {"events": events, "new_status": new_status, **info}
