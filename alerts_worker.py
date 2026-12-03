"""Background alerts for Forex Scanner Pro.

Runs separately from the Streamlit app and sends Telegram and/or e-mail alerts:
  * saved trades: price near entry, entry reached, stop or target touched
  * optional: new scanner setups when a candle closes (--scan intraday|swing|both)

Examples
    python alerts_worker.py                       # check saved trades every 60 s
    python alerts_worker.py --scan intraday       # also scan the 6 majors on each M15 close
    python alerts_worker.py --scan both --pairs 12 --once

Configuration (environment variables override values saved in the app):
    OANDA_ACCESS_TOKEN, OANDA_ENVIRONMENT (practice|live, default live)
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID
    SMTP_HOST, SMTP_PORT, SMTP_USER, SMTP_PASSWORD, ALERT_EMAIL_TO
    TRADES_DB_PATH (same database as the app)

It only reads prices. It never places, changes or closes orders.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import pandas as pd

from fxpro.config import INTERVAL_DURATION, PAIRS
from fxpro.monitor import evaluate_trade
from fxpro.notify import channels_configured, load_alert_config, notify
from fxpro.oanda import OandaClient
from fxpro.risk import fmt_price
from fxpro.scanner import scan_pairs
from fxpro.signals import SignalFilters
from fxpro.storage import (alert_already_sent, get_saved_api_setting, get_trades, init_db, mark_alert_sent,
                           update_trade)

log = logging.getLogger("alerts")

SCAN_INTERVALS = {"intraday": ["15min"], "swing": ["1day"], "both": ["15min", "1day"]}


def check_trades(client, cfg) -> int:
    sent = 0
    trades = [t for t in get_trades() if t["status"] in ("WATCHING", "ENTRY_REACHED", "OPEN")]
    if not trades:
        return 0
    quotes = client.quotes(sorted({t["pair"] for t in trades}), fresh=True)
    for t in trades:
        q = quotes.get(t["pair"])
        if q is None:
            continue
        result = evaluate_trade(t, q)
        if result["new_status"]:
            update_trade(t["id"], status=result["new_status"])
        for kind, message in result["events"]:
            key = f"trade:{t['id']}:{kind}"
            if alert_already_sent(key):
                continue
            errors = notify(cfg, f"Forex Scanner Pro · {kind.replace('_', ' ')}", message)
            if errors:
                log.warning("Alert not sent for %s: %s", key, "; ".join(errors))
            else:
                mark_alert_sent(key)
                sent += 1
                log.info("Sent %s", key)
    return sent


def check_scans(client, cfg, intervals, pairs, last_checked: dict) -> int:
    sent = 0
    now = pd.Timestamp.now(tz="UTC")
    for interval in intervals:
        step = INTERVAL_DURATION[interval]
        bucket = now.floor("D") if interval == "1day" else now.floor(f"{int(step.total_seconds() // 60)}min")
        if last_checked.get(interval) == bucket:
            continue  # this candle has already been scanned
        last_checked[interval] = bucket
        results, errors = scan_pairs(client, pairs, interval, filters=SignalFilters())
        for e in errors:
            log.warning("Scan %s: %s", interval, e)
        for r in results:
            if r["Signal"] not in ("BUY", "SELL"):
                continue
            key = f"scan:{r['Pair']}:{interval}:{pd.Timestamp(r['Time']).isoformat()}:{r['Signal']}"
            if alert_already_sent(key):
                continue
            msg = (f"{r['Signal']} {r['Pair']} ({interval}) · grade {r['Grade']} · {r['Score']}/100\n"
                   f"{r['Setup']}\nEntry {fmt_price(r['Pair'], r['Entry'])} · Stop {fmt_price(r['Pair'], r['Stop'])}"
                   f" · Target 1 {fmt_price(r['Pair'], r['Target_1'])}\n"
                   "Watchlist idea only: check the chart, spread and news before trading.")
            errors = notify(cfg, "Forex Scanner Pro · new setup", msg)
            if errors:
                log.warning("Alert not sent for %s: %s", key, "; ".join(errors))
            else:
                mark_alert_sent(key)
                sent += 1
    return sent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--every", type=int, default=60, help="seconds between checks (default 60)")
    parser.add_argument("--scan", choices=list(SCAN_INTERVALS), help="also alert on new scanner setups")
    parser.add_argument("--pairs", type=int, choices=[6, 12, 28], default=6, help="scan universe size")
    parser.add_argument("--environment", default=os.environ.get("OANDA_ENVIRONMENT", "live"),
                        choices=["practice", "live"])
    parser.add_argument("--once", action="store_true", help="run one check and exit")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    init_db()
    token = os.environ.get("OANDA_ACCESS_TOKEN") or get_saved_api_setting("OANDA_ACCESS_TOKEN")
    if not token:
        log.error("No OANDA token: set OANDA_ACCESS_TOKEN or save one in the app.")
        return 2
    cfg = load_alert_config(get_saved_api_setting)
    if not channels_configured(cfg):
        log.error("No alert channel configured. Set TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID "
                  "or SMTP_HOST + ALERT_EMAIL_TO (in the environment or the app's Alerts settings).")
        return 2
    client = OandaClient(token, args.environment)
    pairs = PAIRS[:args.pairs]
    last_checked: dict = {}
    log.info("Alert worker started (%s, channels: %s)", args.environment, ", ".join(channels_configured(cfg)))
    while True:
        try:
            n = check_trades(client, cfg)
            if args.scan:
                n += check_scans(client, cfg, SCAN_INTERVALS[args.scan], pairs, last_checked)
            if n:
                log.info("%d alert(s) sent", n)
        except Exception as exc:  # keep running through temporary network/API errors
            log.exception("Check failed: %s", exc)
        if args.once:
            return 0
        time.sleep(max(10, args.every))


if __name__ == "__main__":
    sys.exit(main())
