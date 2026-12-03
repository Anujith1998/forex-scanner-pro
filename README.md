# Forex Scanner Pro

Streamlit scanner for OANDA: intraday and swing FX setups, a Gold specialist, position sizing,
projections, a trade tracker/journal, a backtesting lab and background alerts.
It reads market data only and never places, modifies or closes orders.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put the OANDA token in the sidebar (or in `.streamlit/secrets.toml` as `OANDA_ACCESS_TOKEN`).
Tick **Demo mode** in the sidebar to try every tab on synthetic prices without OANDA (e.g. at weekends).
Demo prices are random data. Never trade from them.

Your existing `forex_trades.db` keeps working: put it next to `app.py` (or set `TRADES_DB_PATH`).
New columns are added automatically the first time the app opens it.

## Project layout

| File | What it does |
| --- | --- |
| `app.py` | Streamlit interface (all tabs) |
| `alerts_worker.py` | Background Telegram/e-mail alerts |
| `fxpro/oanda.py` | OANDA client: bid/ask candles, paging past 5,000 candles, parallel rate-limited downloads, currency conversion |
| `fxpro/signals.py` | **One** set of FX and Gold rules used by both the scanners and the backtester |
| `fxpro/backtest.py` | Backtests with real bid/ask fills |
| `fxpro/risk.py` | Pip values, sizing in your account currency, currency exposure, correlation |
| `fxpro/news.py` | Narwhal economic-calendar filter |
| `fxpro/projection.py` | Projection + walk-forward check of the same model |
| `fxpro/storage.py` | SQLite: settings, trades, journal stats, backtest history, sent alerts |
| `fxpro/monitor.py`, `fxpro/notify.py` | Trade monitoring and Telegram/e-mail sending |
| `fxpro/market.py` | Market hours and trading sessions (DST-aware) |
| `fxpro/demo.py` | Synthetic data for demo mode and tests |
| `tests/` | `python -m pytest` (no network needed) |

## Alerts while the app is closed

1. Create a Telegram bot with @BotFather and get your chat ID (or use SMTP e-mail).
2. Enter the details in the sidebar under **Alerts** and press **Send test**.
3. Run the worker on any machine that stays on:

```bash
python alerts_worker.py                    # saved trades: near entry, entry reached, stop/target touched
python alerts_worker.py --scan intraday    # also new M15 setups on the 6 majors at each candle close
python alerts_worker.py --scan both --pairs 12
```

It uses the same database as the app (`TRADES_DB_PATH`) and reads the token from `OANDA_ACCESS_TOKEN`
or the key saved in the app. Set `OANDA_ENVIRONMENT=practice` if your token is a practice token.
Each alert is sent once.

## What changed from the single-file version

**Bug fixes**
- Saved-trades tab no longer crashes when the database can't be opened.
- "Mark as OPEN" pre-fills units from your risk settings (the old default of 10,000 meant 10,000 oz on Gold).
- Requests really are rate-limited and run in parallel (the old caption said they were spaced, but they weren't).
- The environment selector defaults to `OANDA_ENVIRONMENT` from Secrets.
- `ENTRY_REACHED` is now set when price reaches a watched entry.
- FX pullback zone is measured in ATRs, not percent (0.6% was ~12 ATRs on M15, so it almost always passed).
- Backtests skip the first 200 candles while EMA200 warms up.
- The projection hit rate now tests the model that is plotted, with a naive baseline and band coverage.
- Gold's redundant `score >= 85` check removed (every rule was already required).
- `go` no longer shadows Plotly; unused imports removed; projection dates skip weekends;
  confirmation messages survive reruns.

**Improvements**
1. Scanner and backtester share one rule function, so a backtest always tests what the scanner shows.
2. Backtests use OANDA bid/ask candles: buys fill at the ask, exits at the bid, so the real spread is paid.
3. Higher-timeframe filter for FX (M15 → H4, H1/H4 → Daily, Daily → Weekly).
4. Session filter (Tokyo/London/New York, DST-aware) and a live spread filter.
5. Combined-risk panel: net exposure per currency and correlated setups.
6. Position sizing for every pair and Gold in your account currency (detected from OANDA, e.g. CAD).
7. Journal in R-multiples by source, compared with your latest backtests.
8. News filter from the Narwhal economic calendar (blocks setups around high-impact releases).
9. Parallel, rate-limited downloads (28 pairs in a few seconds) and up to 20,000 backtest candles.
10. Background alerts (Telegram/e-mail) plus optional auto-refresh in the tracker.
11. Split into modules with 41 automated tests.

API key handling is unchanged.
