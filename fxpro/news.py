"""Economic-calendar filter using the Narwhal API.

Endpoint: GET https://api.narwhalapi.com/v1/economics/calendar
(Bearer key; ``countries`` uses ISO alpha-3 codes and may repeat; ``importance``
may repeat; ``limit`` is at most 100; pages continue through ``next_cursor``.)
Only releases with an exact ``at`` time (UTC) are used for blocking; releases
known only by date are listed but cannot define a time window.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import requests

NARWHAL_CALENDAR_URL = "https://api.narwhalapi.com/v1/economics/calendar"

CURRENCY_COUNTRIES = {
    "USD": ["USA"], "EUR": ["EMU", "DEU", "FRA", "ITA", "ESP"], "GBP": ["GBR"], "JPY": ["JPN"],
    "CHF": ["CHE"], "AUD": ["AUS"], "CAD": ["CAN"], "NZD": ["NZL"],
}
COUNTRY_CURRENCY = {c: ccy for ccy, countries in CURRENCY_COUNTRIES.items() for c in countries}


@dataclass(frozen=True)
class NewsEvent:
    time: pd.Timestamp
    currency: str
    country: str
    name: str
    importance: str
    status: str


def parse_narwhal_releases(releases: list[dict]) -> list[NewsEvent]:
    out = []
    for r in releases:
        at = r.get("at")
        country = str(r.get("country") or "").upper()
        currency = COUNTRY_CURRENCY.get(country)
        status = str(r.get("status") or "")
        if not at or currency is None or status.lower() in ("cancelled", "canceled"):
            continue
        ts = pd.to_datetime(at, utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        out.append(NewsEvent(ts, currency, country, str(r.get("name") or "Release"),
                             str(r.get("importance") or "unrated"), status))
    return sorted(out, key=lambda e: e.time)


def fetch_narwhal_events(api_key: str, start_date: str, end_date: str,
                         importance=("high",), currencies=None, max_pages: int = 10,
                         session=None, timeout: float = 20.0) -> list[NewsEvent]:
    if not api_key:
        raise ValueError("A Narwhal API key is required for the news filter.")
    currencies = currencies or list(CURRENCY_COUNTRIES)
    countries = sorted({c for ccy in currencies for c in CURRENCY_COUNTRIES.get(ccy, [])})
    params = [("countries", c) for c in countries] + [("importance", i) for i in importance]
    params += [("start_date", start_date), ("end_date", end_date), ("limit", 100)]
    http = session or requests
    releases, cursor = [], None
    for _ in range(max_pages):
        page_params = params + ([("cursor", cursor)] if cursor else [])
        r = http.get(NARWHAL_CALENDAR_URL, params=page_params,
                     headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
                     timeout=timeout)
        if r.status_code != 200:
            try:
                detail = r.json()
            except Exception:
                detail = r.text
            raise RuntimeError(f"Narwhal calendar request failed ({r.status_code}): {detail}")
        body = r.json()
        releases.extend(body.get("releases", []))
        cursor = body.get("next_cursor")
        if not cursor:
            break
    return parse_narwhal_releases(releases)


def instrument_currencies(pair: str) -> set[str]:
    base, quote = pair.split("/")
    # Gold reacts to US releases; XAU itself has no calendar.
    return {c for c in (base, quote) if c in CURRENCY_COUNTRIES}


def news_block(pair: str, when, events, before_min: int = 30, after_min: int = 30) -> NewsEvent | None:
    """First event for the pair's currencies inside [when - after, when + before]."""
    t = pd.Timestamp(when)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    ccys = instrument_currencies(pair)
    for e in events:
        if e.currency not in ccys:
            continue
        if e.time - pd.Timedelta(minutes=before_min) <= t <= e.time + pd.Timedelta(minutes=after_min):
            return e
    return None


def upcoming_events(pair: str, now, events, hours: float = 24) -> list[NewsEvent]:
    t = pd.Timestamp(now)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    ccys = instrument_currencies(pair)
    return [e for e in events if e.currency in ccys and t <= e.time <= t + pd.Timedelta(hours=hours)]
