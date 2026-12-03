"""Shared constants for Forex Scanner Pro."""
from __future__ import annotations

import pandas as pd

PAIRS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "USD/CHF", "AUD/USD", "USD/CAD",
    "NZD/USD", "EUR/GBP", "EUR/JPY", "GBP/JPY", "AUD/JPY", "EUR/CHF",
    "GBP/CHF", "CAD/JPY", "CHF/JPY", "AUD/CAD", "EUR/CAD", "GBP/CAD",
    "NZD/JPY", "AUD/NZD", "EUR/AUD", "GBP/AUD", "NZD/CAD", "CAD/CHF",
    "AUD/CHF", "NZD/CHF", "EUR/NZD", "GBP/NZD",
]
GOLD = "XAU/USD"
ALL_INSTRUMENTS = PAIRS + [GOLD]

# App interval name -> OANDA granularity
GRANULARITY = {"15min": "M15", "1hour": "H1", "4hour": "H4", "1day": "D", "1week": "W"}

# Candle length, used to know when a candle has closed.
INTERVAL_DURATION = {
    "15min": pd.Timedelta(minutes=15),
    "1hour": pd.Timedelta(hours=1),
    "4hour": pd.Timedelta(hours=4),
    "1day": pd.Timedelta(days=1),
    "1week": pd.Timedelta(days=7),
}

INTERVAL_LABEL = {
    "15min": "15-minute", "1hour": "1-hour", "4hour": "4-hour", "1day": "Daily", "1week": "Weekly",
}

# Higher timeframe used as a trend filter for each trading timeframe.
HTF_FOR = {"15min": "4hour", "1hour": "1day", "4hour": "1day", "1day": "1week"}

# Session filters only make sense for intraday candles.
INTRADAY_INTERVALS = {"15min", "1hour", "4hour"}

# Trading sessions in local exchange time, so daylight-saving changes are handled.
SESSIONS = {
    "Tokyo": ("Asia/Tokyo", 9, 18),
    "London": ("Europe/London", 7, 16),
    "New York": ("America/New_York", 8, 17),
}
DEFAULT_SESSIONS = ("London", "New York")

# EMA200 needs this many bars before its value can be trusted.
EMA_WARMUP_BARS = 200

STANDARD_LOT = 100_000

ACCOUNT_CURRENCIES = ["USD", "CAD", "EUR", "GBP", "AUD", "NZD", "CHF", "JPY"]
