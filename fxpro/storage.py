"""SQLite storage: saved settings, trade journal, backtest history and sent alerts."""
from __future__ import annotations

import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

_DEFAULT_DB = Path(__file__).resolve().parent.parent / "forex_trades.db"
_init_lock = threading.Lock()
_initialised: set[str] = set()


def db_path() -> Path:
    # Set TRADES_DB_PATH to a persistent mounted volume on hosted deployments.
    return Path(os.environ.get("TRADES_DB_PATH", str(_DEFAULT_DB)))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect():
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


# Columns added after the first release; created on older databases automatically.
_TRADE_MIGRATIONS = {
    "interval": "TEXT",
    "risk_cash": "REAL",
    "account_currency": "TEXT",
    "pnl_account": "REAL",
}


def init_db(force: bool = False) -> None:
    key = str(db_path())
    if key in _initialised and not force and Path(key).exists():
        return
    with _init_lock, _connect() as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pair TEXT NOT NULL, direction TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'WATCHING',
            planned_entry REAL NOT NULL, actual_entry REAL, stop REAL, target REAL,
            units REAL NOT NULL DEFAULT 0, pip_size REAL NOT NULL, entry_zone_pips REAL NOT NULL DEFAULT 10,
            source TEXT NOT NULL DEFAULT 'Manual', notes TEXT DEFAULT '',
            created_at TEXT NOT NULL, opened_at TEXT, closed_at TEXT, exit_price REAL
        )""")
        existing = {r["name"] for r in conn.execute("PRAGMA table_info(trades)").fetchall()}
        for col, sql_type in _TRADE_MIGRATIONS.items():
            if col not in existing:
                conn.execute(f"ALTER TABLE trades ADD COLUMN {col} {sql_type}")
        conn.execute("""CREATE TABLE IF NOT EXISTS app_settings (
            setting_name TEXT PRIMARY KEY, setting_value TEXT NOT NULL, updated_at TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS backtest_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, source_key TEXT NOT NULL, pair TEXT NOT NULL,
            timeframe TEXT NOT NULL, trades INTEGER NOT NULL, expectancy_r REAL, win_rate REAL,
            holdout_expectancy_r REAL, settings TEXT, run_at TEXT NOT NULL
        )""")
        conn.execute("""CREATE TABLE IF NOT EXISTS alerts_sent (
            alert_key TEXT PRIMARY KEY, sent_at TEXT NOT NULL
        )""")
        conn.commit()
    # Restrict local database permissions where the operating system supports it.
    try:
        os.chmod(db_path(), 0o600)
    except OSError:
        pass
    _initialised.add(key)


# -------------------------------------------------------------------- settings
def get_saved_api_setting(name: str) -> str:
    try:
        init_db()
        with _connect() as conn:
            row = conn.execute("SELECT setting_value FROM app_settings WHERE setting_name=?", (name,)).fetchone()
            return str(row["setting_value"]) if row else ""
    except Exception:
        return ""


def save_api_setting(name: str, value: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO app_settings(setting_name, setting_value, updated_at) VALUES(?,?,?) "
            "ON CONFLICT(setting_name) DO UPDATE SET setting_value=excluded.setting_value, "
            "updated_at=excluded.updated_at",
            (name, value, _now()),
        )
        conn.commit()


def delete_api_setting(name: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM app_settings WHERE setting_name=?", (name,))
        conn.commit()


# ---------------------------------------------------------------------- trades
def _finite_or_none(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def save_trade(pair, direction, entry, stop, target, pip, zone_pips, source, notes="",
               interval=None, risk_cash=None, account_currency=None) -> int:
    init_db()
    with _connect() as conn:
        cur = conn.execute(
            """INSERT INTO trades (pair, direction, status, planned_entry, stop, target, units, pip_size,
                   entry_zone_pips, source, notes, created_at, interval, risk_cash, account_currency)
               VALUES (?, ?, 'WATCHING', ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (pair, direction, float(entry), _finite_or_none(stop), _finite_or_none(target), float(pip),
             max(float(zone_pips), 0.1), str(source), str(notes), _now(), interval,
             _finite_or_none(risk_cash), account_currency))
        conn.commit()
        return int(cur.lastrowid)


def get_trades() -> list[dict]:
    init_db()
    with _connect() as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM trades ORDER BY id DESC").fetchall()]


_UPDATABLE = {"status", "actual_entry", "units", "opened_at", "closed_at", "exit_price", "notes", "stop",
              "target", "risk_cash", "account_currency", "pnl_account"}


def update_trade(trade_id, **fields) -> None:
    clean = {k: v for k, v in fields.items() if k in _UPDATABLE}
    if not clean:
        return
    init_db()
    sql = ", ".join(f"{k}=?" for k in clean)
    with _connect() as conn:
        conn.execute(f"UPDATE trades SET {sql} WHERE id=?", [*clean.values(), int(trade_id)])
        conn.commit()


def delete_trade(trade_id) -> None:
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM trades WHERE id=?", (int(trade_id),))
        conn.commit()


# ---------------------------------------------------------------- journal stats
def trade_r_multiple(t: dict) -> float | None:
    """Result of a closed trade in R, using the actual fill and the planned stop."""
    entry, exit_px, stop = (_finite_or_none(t.get(k)) for k in ("actual_entry", "exit_price", "stop"))
    if entry is None or exit_px is None or stop is None:
        return None
    risk = abs(entry - stop)
    if risk <= 0:
        return None
    sign = 1.0 if t.get("direction") == "BUY" else -1.0
    return sign * (exit_px - entry) / risk


def journal_stats(trades: list[dict]) -> pd.DataFrame:
    rows = []
    for t in trades:
        if t.get("status") != "CLOSED":
            continue
        r = trade_r_multiple(t)
        if r is not None:
            rows.append({"Source": t.get("source") or "Manual", "R": r})
    cols = ["Source", "Trades", "Win rate %", "Avg R (expectancy)", "Total R", "Best R", "Worst R"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)

    def summarize(g):
        return pd.Series({"Trades": len(g), "Win rate %": round((g.R > 0).mean() * 100, 1),
                          "Avg R (expectancy)": round(g.R.mean(), 2), "Total R": round(g.R.sum(), 2),
                          "Best R": round(g.R.max(), 2), "Worst R": round(g.R.min(), 2)})
    by_source = [summarize(g).rename(src) for src, g in df.groupby("Source")]
    out = pd.DataFrame(by_source)
    out.loc["All trades"] = summarize(df)
    out.index.name = "Source"
    out["Trades"] = out["Trades"].astype(int)
    return out.reset_index()[cols]


# --------------------------------------------------------------- backtest runs
def save_backtest_run(source_key: str, pair: str, timeframe: str, summary: dict,
                      holdout_expectancy, settings: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute(
            """INSERT INTO backtest_runs (source_key, pair, timeframe, trades, expectancy_r, win_rate,
                   holdout_expectancy_r, settings, run_at) VALUES (?,?,?,?,?,?,?,?,?)""",
            (source_key, pair, timeframe, int(summary.get("trades") or 0), _finite_or_none(summary.get("expectancy_R")),
             _finite_or_none(summary.get("win_rate")), _finite_or_none(holdout_expectancy), settings, _now()))
        conn.commit()


def latest_backtest_runs() -> pd.DataFrame:
    """Most recent run for each (source, pair)."""
    init_db()
    with _connect() as conn:
        rows = conn.execute("""SELECT b.* FROM backtest_runs b
            JOIN (SELECT source_key, pair, MAX(id) AS max_id FROM backtest_runs GROUP BY source_key, pair) m
            ON b.id = m.max_id ORDER BY b.source_key, b.pair""").fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def backtest_expectancy_by_source() -> dict:
    """Trade-weighted expectancy of the latest run per pair, grouped by source."""
    runs = latest_backtest_runs()
    out = {}
    if runs.empty:
        return out
    for src, g in runs.groupby("source_key"):
        g = g.dropna(subset=["expectancy_r"])
        if g.empty or g.trades.sum() == 0:
            continue
        out[src] = {"expectancy_R": float((g.expectancy_r * g.trades).sum() / g.trades.sum()),
                    "trades": int(g.trades.sum()), "pairs": ", ".join(sorted(g.pair.unique()))}
    return out


# ---------------------------------------------------------------------- alerts
def alert_already_sent(key: str) -> bool:
    init_db()
    with _connect() as conn:
        return conn.execute("SELECT 1 FROM alerts_sent WHERE alert_key=?", (key,)).fetchone() is not None


def mark_alert_sent(key: str) -> None:
    init_db()
    with _connect() as conn:
        conn.execute("INSERT OR IGNORE INTO alerts_sent(alert_key, sent_at) VALUES (?, ?)", (key, _now()))
        conn.commit()
