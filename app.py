"""Forex Scanner Pro — Streamlit app.

Run with:  streamlit run app.py
The app reads OANDA market data only. It never places, modifies or closes orders.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from fxpro.backtest import backtest_fx_rules, backtest_gold_mtf, htf_count_for, split_backtest_results
from fxpro.config import (ACCOUNT_CURRENCIES, ALL_INSTRUMENTS, DEFAULT_SESSIONS, GOLD, HTF_FOR, INTERVAL_DURATION,
                          INTERVAL_LABEL, PAIRS, SESSIONS, STANDARD_LOT)
from fxpro.demo import DemoClient
from fxpro.indicators import indicators
from fxpro.market import future_bar_times, session_label
from fxpro.monitor import (WATCHING_STATUSES, evaluate_trade, exit_side_price, gold_entry_proximity)
from fxpro.news import fetch_narwhal_events, news_block, upcoming_events
from fxpro.notify import ALERT_SETTING_NAMES, channels_configured, load_alert_config, notify
from fxpro.oanda import OandaClient
from fxpro.projection import projection_model
from fxpro.risk import (correlated_setups, currency_exposure, fmt_price, pip_size, pip_value, pnl_account,
                        split_pair, units_for_risk, units_precision)
from fxpro.scanner import scan_pairs, suggest_units
from fxpro.signals import (BUY, SELL, FXRules, SignalFilters, latest_gold_setup, spread_too_wide, trend_states)
from fxpro.storage import (backtest_expectancy_by_source, delete_api_setting, delete_trade, get_saved_api_setting,
                           get_trades, init_db, journal_stats, latest_backtest_runs, save_api_setting,
                           save_backtest_run, save_trade, trade_r_multiple, update_trade)

st.set_page_config(page_title="Forex Scanner Pro", page_icon="💱", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 12% 0%, #142b49 0, #08111f 45%);}
[data-testid="stHeader"] {background: rgba(8,17,31,.78);}
.block-container {padding-top:1.3rem; max-width:1550px;}
.hero {padding:1.25rem 1.4rem;border:1px solid #294866;border-radius:18px;
background:linear-gradient(115deg,#132944,#101c30);margin-bottom:1rem;}
.hero h1 {margin:0;color:#f3f7ff;font-size:2.1rem;}
.hero p {margin:.35rem 0 0;color:#b4c7df;}
.note {padding:.8rem 1rem;border-radius:12px;background:#1b2b42;
border:1px solid #355374;color:#dce9f8;margin-bottom:.8rem;}
.good {color:#70edb0;font-weight:800;}
.bad {color:#ff8994;font-weight:800;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>💱 FOREX SCANNER PRO</h1>
  <p>Intraday + swing setups · OANDA live feed · Gold specialist · multi-timeframe, session, spread & news filters · risk-based sizing</p>
</div>
""", unsafe_allow_html=True)

SOURCE_FOR_INTERVAL = {"15min": "Intraday setups scanner", "1day": "Swing setups scanner"}


# ------------------------------------------------------------------ API keys
def _streamlit_secret(name: str, default: str = "") -> str:
    try:
        return str(st.secrets.get(name, default) or "").strip()
    except Exception:
        return default


def oanda_token_value():
    typed = str(st.session_state.get("oanda_token", "") or "").strip()
    # Secrets configured by the hosting platform take precedence over the local DB.
    return typed or _streamlit_secret("OANDA_ACCESS_TOKEN") or get_saved_api_setting("OANDA_ACCESS_TOKEN")


def narwhal_api_key_value():
    typed = str(st.session_state.get("narwhal_api_key", "") or "").strip()
    return typed or _streamlit_secret("NARWHAL_API_KEY") or get_saved_api_setting("NARWHAL_API_KEY")


def oanda_environment_value():
    saved = _streamlit_secret("OANDA_ENVIRONMENT", "live") or "live"
    selected = st.session_state.get("oanda_environment", saved)
    return "live" if str(selected).lower() == "live" else "practice"


@st.cache_resource(show_spinner=False)
def get_client(token: str, environment: str) -> OandaClient:
    return OandaClient(token, environment)


@st.cache_resource(show_spinner=False)
def get_demo_client(currency: str) -> DemoClient:
    return DemoClient(currency)


@st.cache_data(ttl=1800, show_spinner=False)
def load_news(api_key: str, start: str, end: str, include_medium: bool):
    importance = ("high", "medium") if include_medium else ("high",)
    return fetch_narwhal_events(api_key, start, end, importance=importance)


def fmt_units(units, precision: int = 0) -> str:
    return f"{units:,.{precision}f}" if units is not None and np.isfinite(units) else "—"


# ------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Scanner controls")
    st.caption("Market data provider: OANDA v20")
    default_env = oanda_environment_value()
    st.selectbox("OANDA environment", ["practice", "live"], index=0 if default_env == "practice" else 1,
                 format_func=lambda x: "Practice / demo" if x == "practice" else "Live account",
                 key="oanda_environment",
                 help="Choose the environment that matches your OANDA token. The scanner reads market data and does not place orders.")

    # Populate saved credentials once per session before creating the input widgets.
    if "oanda_token" not in st.session_state:
        st.session_state["oanda_token"] = (
            _streamlit_secret("OANDA_ACCESS_TOKEN") or get_saved_api_setting("OANDA_ACCESS_TOKEN")
        )
    if "narwhal_api_key" not in st.session_state:
        st.session_state["narwhal_api_key"] = (
            _streamlit_secret("NARWHAL_API_KEY") or get_saved_api_setting("NARWHAL_API_KEY")
        )

    with st.expander("🔐 API keys & connections", expanded=True):
        st.text_input("OANDA API access token", type="password", key="oanda_token",
                      help="Your OANDA personal access token. Use Streamlit Secrets for the most secure hosted setup.")
        st.text_input("Narwhal API key", type="password", key="narwhal_api_key",
                      help="Your Narwhal key. It powers the economic-calendar news filter.")
        if st.button("💾 Save API keys", key="save_api_credentials", use_container_width=True):
            saved_count = 0
            oanda_to_save = str(st.session_state.get("oanda_token", "") or "").strip()
            narwhal_to_save = str(st.session_state.get("narwhal_api_key", "") or "").strip()
            try:
                if oanda_to_save:
                    save_api_setting("OANDA_ACCESS_TOKEN", oanda_to_save)
                    saved_count += 1
                if narwhal_to_save:
                    save_api_setting("NARWHAL_API_KEY", narwhal_to_save)
                    saved_count += 1
                if saved_count:
                    st.success(f"Saved {saved_count} API key(s) in the app's local settings database.")
                else:
                    st.warning("Enter at least one API key before saving.")
            except Exception as exc:
                st.error(f"Could not save API keys: {exc}")
        if st.button("Clear locally saved API keys", key="clear_api_credentials", use_container_width=True):
            try:
                delete_api_setting("OANDA_ACCESS_TOKEN")
                delete_api_setting("NARWHAL_API_KEY")
                st.session_state["oanda_token"] = ""
                st.session_state["narwhal_api_key"] = ""
                st.success("Locally saved API keys cleared. Keys configured in Streamlit Secrets remain active.")
                st.rerun()
            except Exception as exc:
                st.error(f"Could not clear saved API keys: {exc}")
        st.caption("Local database storage is not encrypted. Do not commit forex_trades.db to GitHub. "
                   "For a hosted app, use Streamlit Secrets or a persistent private volume.")

    token = oanda_token_value()
    narwhal_key = narwhal_api_key_value()
    environment = oanda_environment_value()

    demo_mode = st.checkbox("Demo mode (synthetic prices)", key="demo_mode",
                            help="Runs every tab on generated random-walk prices so you can try the app without "
                                 "OANDA (e.g. at weekends). Never trade from demo-mode output.")
    client = None
    account_ccy = None
    if demo_mode:
        account_ccy = st.selectbox("Demo account currency", ACCOUNT_CURRENCIES, key="demo_ccy")
        client = get_demo_client(account_ccy)
    elif token:
        client = get_client(token, environment)
        try:
            account_ccy = client.account_currency()
            st.caption(f"OANDA token available · account currency **{account_ccy}** detected")
        except Exception as exc:
            st.caption(f"OANDA token available · account details unavailable ({exc})")
    else:
        st.caption("Add and save your OANDA API token to enable market-data scans")
    if account_ccy is None:
        account_ccy = st.selectbox("Account currency", ACCOUNT_CURRENCIES, key="manual_account_ccy",
                                   help="Used for risk sizing until it can be read from OANDA.")
    if narwhal_key:
        st.caption("Narwhal API key available")
    st.divider()

    capital = st.number_input(f"Account capital ({account_ccy})", min_value=50.0, max_value=10_000_000.0,
                              value=1000.0, step=50.0)
    risk_pct = st.slider("Risk per trade (%)", min_value=0.25, max_value=2.0, value=1.0, step=0.25)
    risk_cash = capital * risk_pct / 100
    st.metric("Planned risk per trade", f"{risk_cash:,.2f} {account_ccy}")
    pair_count = st.selectbox("Scan universe", [6, 12, 28], index=0, key="scan_universe",
                              format_func=lambda x: f"{x} major pairs" if x == 6 else (
                                  "12 liquid pairs" if x == 12 else "28 major + cross pairs"))
    selected_pairs = PAIRS[:pair_count]

    with st.expander("🧭 Signal filters", expanded=False):
        require_htf = st.checkbox("Require higher-timeframe trend agreement", value=True, key="f_htf",
                                  help="15-minute setups need the 4-hour trend to agree; daily setups need the weekly trend.")
        sessions = st.multiselect("Intraday trading sessions", list(SESSIONS), default=list(DEFAULT_SESSIONS),
                                  key="f_sessions", help="Intraday signals are only allowed when the candle closes "
                                                         "inside one of these sessions. Leave empty for any time.")
        use_spread = st.checkbox("Block setups with a wide spread", value=True, key="f_spread_on")
        max_spread_pct = st.slider("Largest spread allowed (% of stop distance)", 5, 50, 25, 5, key="f_spread",
                                   disabled=not use_spread)
        news_enabled = st.checkbox("Block setups around high-impact news (Narwhal)", value=bool(narwhal_key),
                                   key="f_news", disabled=not narwhal_key,
                                   help="Needs a Narwhal API key." if not narwhal_key else None)
        news_before = st.number_input("Minutes before a release", 0, 240, 30, 5, key="f_news_before")
        news_after = st.number_input("Minutes after a release", 0, 240, 30, 5, key="f_news_after")
        news_medium = st.checkbox("Also block medium-impact releases", value=False, key="f_news_medium")
        corr_threshold = st.slider("Warn when setups are correlated above", 0.5, 0.95, 0.7, 0.05, key="f_corr")
    filters = SignalFilters(require_htf=require_htf, sessions=tuple(sessions),
                            max_spread_frac=(max_spread_pct / 100.0) if use_spread else None)
    rules = FXRules()

    with st.expander("🔔 Alerts (Telegram / e-mail)", expanded=False):
        if "alert_cfg_loaded" not in st.session_state:
            for name, value in load_alert_config(get_saved_api_setting).items():
                st.session_state[f"alert_{name}"] = value
            st.session_state["alert_cfg_loaded"] = True
        st.text_input("Telegram bot token", type="password", key="alert_TELEGRAM_BOT_TOKEN")
        st.text_input("Telegram chat ID", key="alert_TELEGRAM_CHAT_ID")
        st.caption("Optional e-mail")
        st.text_input("SMTP host", key="alert_SMTP_HOST")
        st.text_input("SMTP port", key="alert_SMTP_PORT", placeholder="587")
        st.text_input("SMTP user", key="alert_SMTP_USER")
        st.text_input("SMTP password", type="password", key="alert_SMTP_PASSWORD")
        st.text_input("Send alerts to (e-mail)", key="alert_ALERT_EMAIL_TO")
        alert_cfg = {n: str(st.session_state.get(f"alert_{n}", "") or "").strip() for n in ALERT_SETTING_NAMES}
        a1, a2 = st.columns(2)
        if a1.button("Save", key="save_alert_cfg", use_container_width=True):
            for n, v in alert_cfg.items():
                if v:
                    save_api_setting(n, v)
                else:
                    delete_api_setting(n)
            st.success("Alert settings saved.")
        if a2.button("Send test", key="test_alert", use_container_width=True):
            errs = notify(alert_cfg, "Forex Scanner Pro · test alert", "Alerts are working.")
            if errs:
                st.error("; ".join(errs))
            else:
                st.success("Test alert sent.")
        configured = channels_configured(alert_cfg)
        st.caption(f"Configured channels: {', '.join(configured) if configured else 'none yet'}.")
        st.caption("Alerts are sent by the separate `alerts_worker.py` process, so they work while this page is "
                   "closed. See README.md. Settings are stored unencrypted in the local database.")
    st.divider()
    st.caption("OANDA market-data connection only. No orders are placed by this scanner.")

if demo_mode:
    st.error("DEMO MODE — every price on this page is synthetic random data. Nothing here reflects the real market.")


def current_news_events():
    """(events, error) for the news filter, or (None, None) when it is off."""
    if not (news_enabled and narwhal_key):
        return None, None
    today = datetime.now(timezone.utc).date()
    try:
        return load_news(narwhal_key, str(today - timedelta(days=1)), str(today + timedelta(days=2)), news_medium), None
    except Exception as exc:
        return None, str(exc)


def filters_summary(interval: str) -> str:
    parts = []
    if filters.require_htf and interval in HTF_FOR:
        parts.append(f"{INTERVAL_LABEL[HTF_FOR[interval]]} trend must agree")
    if interval in ("15min", "1hour", "4hour"):
        parts.append(f"sessions: {session_label(filters.sessions)}")
    if filters.max_spread_frac:
        parts.append(f"spread ≤ {filters.max_spread_frac:.0%} of stop")
    if news_enabled and narwhal_key:
        parts.append(f"no trades {news_before} min before / {news_after} min after "
                     f"{'high/medium' if news_medium else 'high'}-impact news")
    return " · ".join(parts) if parts else "no extra filters"


def build_projection_chart(raw: pd.DataFrame, forecast: dict, pair: str, interval: str):
    hist = raw.tail(100).copy()
    ind = indicators(raw).tail(100)
    last_time = hist.index[-1]
    future_times = future_bar_times(last_time, INTERVAL_DURATION[interval], forecast["horizon"])
    fig = go.Figure()
    fig.add_trace(go.Candlestick(x=hist.index, open=hist.open, high=hist.high, low=hist.low, close=hist.close,
                                 name="OANDA candles", increasing_line_color="#16a34a",
                                 decreasing_line_color="#ef4444"))
    if len(ind):
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA20, name="EMA 20", line=dict(color="#f59e0b", width=1.2)))
        fig.add_trace(go.Scatter(x=ind.index, y=ind.EMA50, name="EMA 50", line=dict(color="#8b5cf6", width=1.2)))
    start_x = [last_time] + list(future_times)
    p0 = forecast["price"]
    fig.add_trace(go.Scatter(x=start_x, y=[p0] + list(forecast["upper"]), mode="lines", line=dict(width=0),
                             showlegend=False, hoverinfo="skip", name="Upper scenario"))
    fig.add_trace(go.Scatter(x=start_x, y=[p0] + list(forecast["lower"]), mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor="rgba(59,130,246,0.13)", name="Scenario range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=start_x, y=[p0] + list(forecast["center"]), mode="lines+markers",
                             name="Central projection", line=dict(color="#38bdf8", width=3, dash="dash"),
                             marker=dict(size=5)))
    fig.add_hline(y=p0, line_dash="dot", line_color="gray", annotation_text="Last completed close")
    fig.update_layout(title=f"{pair} · OANDA candlesticks + {forecast['horizon']}-candle projection",
                      height=620, template="plotly_dark", xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      margin=dict(l=15, r=15, t=75, b=15), yaxis_title="Price", hovermode="x unified")
    return fig


def show_projection_metrics(forecast: dict, pip: float, key_prefix: str = ""):
    m1, m2, m3, m4 = st.columns(4)
    direction = "UP" if forecast["center"][-1] > forecast["price"] else ("DOWN" if forecast["center"][-1] < forecast["price"] else "FLAT")
    m1.metric("Projected central direction", direction)
    m2.metric("Past direction hit rate", f"{forecast['hit_rate']:.1f}%" if forecast["hit_rate"] is not None else "Too few samples",
              help="How often this same model called the direction right over the same horizon in the past.")
    m3.metric("Naive baseline", f"{forecast['baseline_rate']:.1f}%" if forecast["baseline_rate"] is not None else "—",
              help="Hit rate from always predicting whichever direction was more common. The model only adds "
                   "information if it beats this.")
    m4.metric("Band coverage", f"{forecast['band_coverage']:.0f}%" if forecast["band_coverage"] is not None else "—",
              help="Share of past forecasts where price finished inside the shaded range.")
    move = abs(float(forecast["center"][-1]) - forecast["price"]) / pip
    verdict = ""
    if forecast["hit_rate"] is not None and forecast["baseline_rate"] is not None:
        edge = forecast["hit_rate"] - forecast["baseline_rate"]
        verdict = (f" The model beat the naive baseline by {edge:.1f} points in this sample." if edge > 0 else
                   f" The model did **not** beat the naive baseline ({edge:+.1f} points), so treat the direction as noise.")
    st.caption(f"Central scenario move: about {move:.1f} pips over {forecast['horizon']} candles. "
               f"Validated on {forecast['samples']} past forecasts.{verdict} Past results are not a future win probability.")


tab_intraday, tab_swing, tab_gold, tab_risk, tab_duration, tab_prediction, tab_tracker, tab_lab = st.tabs([
    "⚡ Intraday scanner", "📈 Swing scanner", "🥇 Gold specialist", "🧮 Position sizing",
    "⏳ Trade duration calculator", "🔮 Pro prediction engine", "📌 Saved trades", "🧪 Strategy Lab",
])


# ------------------------------------------------------------------ scanners
def show_scan(tab, label, interval):
    with tab:
        st.subheader(label)
        interval_label = "15-minute candles" if interval == "15min" else "daily candles"
        st.caption(f"Chart interval: {interval_label} · 300 completed OANDA candles per pair · Filters: "
                   f"{filters_summary(interval)}. Signals are watchlist ideas, not orders.")
        with st.expander("Technical terms explained in simple language"):
            st.markdown("""
            - **RSI — buying/selling pressure:** A 0–100 reading showing which side has been stronger recently. It can show when a move is stretched, but it does not predict a reversal.
            - **ATR — typical movement:** An estimate of how far price usually moves in one candle. It measures movement, not direction.
            - **EMA — average price line:** A smoothed line that helps show price direction. The 20 line reacts faster; the 50 and 200 show broader direction.
            - **Pullback zone:** Price within a set number of ATRs of the 20 EMA, so "near the average" means the same thing on every timeframe.
            - **MACD — momentum check:** Compares faster and slower averages to show whether upward or downward momentum is strengthening.
            - **Higher-timeframe filter:** A 15-minute BUY is only allowed when the 4-hour trend is also up (daily setups use the weekly trend).
            - **Session filter:** Intraday signals only count during the trading sessions you pick, when spreads are tighter and moves are cleaner.
            - **Pip:** A small standard unit of currency movement. Most pairs use 0.0001; yen pairs usually use 0.01.
            - **Stop-loss / Target:** Planned exits to limit a loss / take profit. Targets are not guaranteed to be reached.
            - **A/B/C/D grade:** A summary of how many scanner rules agree. It is not a win rate or a probability of profit.
            """)
        if client is None:
            st.warning("Add your OANDA API token under Scanner controls → API keys & connections, then select Save API keys "
                       "(or switch on Demo mode to try the app). The trade-duration calculator works without an API token.")
            st.markdown("""
            1. Sign in to your existing [OANDA account](https://www.oanda.com/).
            2. Open OANDA Hub → Trading Tools → OANDA API (or Manage API Access).
            3. Generate and securely save your **live-account** API token.
            4. Paste it into the password field and keep the environment set to **Live account**.

            **Security:** Your API token is sensitive and can authorize account actions. Never share it in chat or commit it to GitHub. Prefer Streamlit Secrets.
            """)
            return
        c1, c2 = st.columns([1, 3])
        with c1:
            scan_clicked = st.button(f"Scan {label}", type="primary", key=f"scan_{interval}", use_container_width=True)
        with c2:
            st.caption("Manual scans only. Pairs are downloaded in parallel (rate-limited), so even 28 pairs take a few seconds.")
        state_key, errors_key = f"results_{interval}", f"errors_{interval}"
        if scan_clicked:
            client.clear_cache("candles")
            news_events, news_err = current_news_events()
            progress = st.progress(0.0, text="Connecting to market data…")

            def on_progress(done, total):
                progress.progress(done / total, text=f"Downloaded {done}/{total} candle sets")

            results, errors = scan_pairs(client, selected_pairs, interval, rules, filters, 300, news_events,
                                         int(news_before), int(news_after), progress=on_progress)
            progress.empty()
            if news_err:
                errors.append(f"News filter unavailable, so news was not checked: {news_err}")
            for r in results:
                r["Units"], r["Units_precision"] = None, 0
                if r["Base_signal"] in (BUY, SELL):
                    try:
                        units, _, spec = suggest_units(client, r["Pair"], abs(r["Entry"] - r["Stop"]), risk_cash, account_ccy)
                        r["Units"], r["Units_precision"] = units, units_precision(spec)
                    except Exception as exc:
                        r["Sizing_error"] = str(exc)
            st.session_state[state_key] = results
            st.session_state[errors_key] = errors
            st.session_state[f"news_{interval}"] = news_events or []
            st.session_state[f"time_{interval}"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        results = st.session_state.get(state_key, [])
        errors = st.session_state.get(errors_key, [])
        if results:
            stamp = st.session_state.get(f"time_{interval}", "")
            actionable = [x for x in results if x["Signal"] != "WAIT"]
            blocked = [x for x in results if x["Signal"] == "WAIT" and x["Base_signal"] != "WAIT"]
            a_count = sum(x["Grade"] == "A" for x in actionable)
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Pairs analysed", len(results))
            m2.metric("BUY setups", sum(x["Signal"] == BUY for x in results))
            m3.metric("SELL setups", sum(x["Signal"] == SELL for x in results))
            m4.metric("Best-quality setups", a_count)
            m5.metric("Blocked by filters", len(blocked))
            st.caption(f"Last scan: {stamp}")
            if not actionable:
                st.warning("No confirmed entry setup passed all rules and filters. Do not force a trade.")
            elif a_count:
                st.success(f"{a_count} high-quality setup(s) matched the scanner rules. Check the live price before considering a trade.")
            else:
                st.info("Some possible setups appeared, but none met the highest quality level. Treat them as watchlist candidates.")

            st.subheader("Top 3 trade picks · with prediction charts")
            top_picks = actionable[:3]
            if not top_picks:
                st.info("No BUY or SELL setups are confirmed right now. Prediction charts will appear here when qualifying picks are found.")
            else:
                st.caption("Ranked by rule-match score. Suggested size risks your planned amount at the stop, "
                           f"converted into {account_ccy} with live prices.")
                cards = st.columns(len(top_picks))
                for rank, (col, item) in enumerate(zip(cards, top_picks), start=1):
                    with col:
                        color = "good" if item["Signal"] == BUY else "bad"
                        st.markdown(f"**#{rank} {item['Pair']}** · <span class='{color}'>{item['Signal']}</span>", unsafe_allow_html=True)
                        st.markdown(f"**{item['Grade']} · {item['Score']}/100 strength**")
                        st.caption(item["Setup"])
                        st.write(f"Entry: `{fmt_price(item['Pair'], item['Entry'])}`")
                        st.write(f"Stop: `{fmt_price(item['Pair'], item['Stop'])}`")
                        st.write(f"Target 1: `{fmt_price(item['Pair'], item['Target_1'])}`")
                        st.write(f"Target 2: `{fmt_price(item['Pair'], item['Target_2'])}`")
                        st.write(f"Stop distance: `{item['Risk_pips']:.1f} pips`")
                        st.write(f"Suggested size: `{fmt_units(item.get('Units'), item.get('Units_precision', 0))} units` "
                                 f"(risk ≈ {risk_cash:,.2f} {account_ccy})")
                        if item.get("Spread_pips") is not None:
                            st.write(f"Live spread: {item['Spread_pips']:.1f} pips")
                        st.write(f"Higher-timeframe trend: {item['HTF_trend']}")
                        upcoming = upcoming_events(item["Pair"], datetime.now(timezone.utc),
                                                   st.session_state.get(f"news_{interval}", []), hours=24)
                        if upcoming:
                            ev = upcoming[0]
                            st.write(f"Next news: {ev.currency} {ev.name} at {ev.time:%a %H:%M} UTC")
                        st.write(f"Buying/selling pressure: {item['Pressure']:.1f}/100")
                        if st.button("＋ Save this setup", key=f"save_pick_{interval}_{rank}_{item['Pair']}", use_container_width=True):
                            try:
                                zone = max(2.0, float(item["Typical_move_pips"]) * 0.5)
                                trade_id = save_trade(item["Pair"], item["Signal"], item["Entry"], item["Stop"], item["Target_1"],
                                                      pip_size(item["Pair"]), zone, f"{label} scanner", item["Setup"],
                                                      interval=interval, risk_cash=risk_cash, account_currency=account_ccy)
                                st.success(f"Saved to Trade Tracker · ID {trade_id}")
                            except Exception as exc:
                                st.error(f"Could not save trade: {exc}")

                if len(actionable) >= 2:
                    st.subheader("Combined risk check")
                    exposure = currency_exposure([(x["Pair"], x["Signal"], 1.0) for x in actionable])
                    correlated = correlated_setups(actionable, threshold=corr_threshold)
                    e1, e2 = st.columns(2)
                    with e1:
                        st.caption("Net exposure per currency if you took every setup (1R each)")
                        st.dataframe(exposure, use_container_width=True, hide_index=True)
                    with e2:
                        st.caption(f"Setups that move together (effective correlation ≥ {corr_threshold:.2f})")
                        if correlated:
                            st.dataframe(pd.DataFrame(correlated), use_container_width=True, hide_index=True)
                        else:
                            st.write("No highly correlated pairs among these setups.")
                    heavy = exposure[exposure["Net exposure (R)"].abs() >= 2]
                    if not heavy.empty or correlated:
                        names = ", ".join(f"{c} ({v:+.0f}R)" for c, v in zip(heavy["Currency"], heavy["Net exposure (R)"]))
                        st.warning("Taking all of these would concentrate risk"
                                   + (f": {names}" if names else "") + ". Correlated trades tend to win or lose together, "
                                   "so consider taking only the strongest one or splitting your risk between them.")

                for rank, item in enumerate(top_picks, start=1):
                    with st.expander(f"#{rank} {item['Pair']} · {item['Signal']} · Open prediction chart", expanded=(rank == 1)):
                        try:
                            forecast = projection_model(item["Raw"], horizon=12)
                            pfig = build_projection_chart(item["Raw"], forecast, item["Pair"], interval)
                            st.plotly_chart(pfig, use_container_width=True, key=f"top_pick_projection_{interval}_{rank}_{item['Pair']}")
                            show_projection_metrics(forecast, pip_size(item["Pair"]))
                        except Exception as exc:
                            st.warning(f"Prediction chart unavailable for {item['Pair']}: {exc}")

            if blocked:
                with st.expander(f"Setups blocked by filters ({len(blocked)})"):
                    st.dataframe(pd.DataFrame([{"Pair": x["Pair"], "Would have been": x["Base_signal"],
                                                "Score": x["Score"], "Blocked by": x["Blocked_by"]} for x in blocked]),
                                 use_container_width=True, hide_index=True)

            rows = []
            for x in results:
                row = {k: x[k] for k in ["Pair", "Signal", "Grade", "Score", "Setup", "HTF_trend", "Blocked_by", "Price",
                                         "Pressure", "Typical_move_pips", "Risk_pips", "Time"]}
                row["Spread_pips"] = x.get("Spread_pips")
                rows.append(row)
            frame = pd.DataFrame(rows).rename(columns={
                "Grade": "Quality level", "Score": "Rule match score", "Setup": "Why it appeared",
                "HTF_trend": "Higher-timeframe trend", "Blocked_by": "Blocked by",
                "Pressure": "Buying/selling pressure (0–100)", "Typical_move_pips": "Usual movement (pips)",
                "Risk_pips": "Stop distance (pips)", "Time": "Last candle time", "Spread_pips": "Live spread (pips)",
            })
            st.subheader("All results, ranked from strongest match")
            st.dataframe(frame, use_container_width=True, hide_index=True,
                         column_config={"Price": st.column_config.NumberColumn("Current price", format="%.5f"),
                                        "Buying/selling pressure (0–100)": st.column_config.NumberColumn(format="%.1f"),
                                        "Usual movement (pips)": st.column_config.NumberColumn(format="%.1f"),
                                        "Stop distance (pips)": st.column_config.NumberColumn(format="%.1f"),
                                        "Live spread (pips)": st.column_config.NumberColumn(format="%.1f")})
            chart_pair = st.selectbox("Chart pair", [x["Pair"] for x in results], key=f"chart_{interval}")
            chosen = next(x for x in results if x["Pair"] == chart_pair)
            st.subheader(f"{chart_pair} · price direction")
            st.line_chart(chosen["Chart"].rename(columns={
                "close": "Closing price", "EMA20": "Short-term average (20)",
                "EMA50": "Medium-term average (50)", "EMA200": "Long-term average (200)"}), height=320)
            st.download_button("Download scan CSV", frame.to_csv(index=False).encode("utf-8"),
                               file_name=f"forex_{interval}_scan.csv", mime="text/csv", key=f"csv_{interval}")
        elif errors:
            st.warning("No scan results were produced. Check the OANDA token, account type, environment, and instrument availability.")
        if errors:
            with st.expander(f"Provider messages ({len(errors)})"):
                for e in errors:
                    st.write("• " + e)


show_scan(tab_intraday, "Intraday setups", "15min")
show_scan(tab_swing, "Swing setups", "1day")


# --------------------------------------------------------------------- Gold
with tab_gold:
    st.subheader("XAU/USD · dedicated Gold analysis")
    st.caption("Gold has separate multi-timeframe rules and OANDA instrument metadata. Signals use completed candles; "
               f"nothing here places an order. Session filter: {session_label(filters.sessions)}.")
    if client is None:
        st.warning("Enter your OANDA API token in the sidebar (or switch on Demo mode) to run the Gold analysis.")
    else:
        try:
            gold_spec = client.instrument_spec(GOLD)
            gold_pip = pip_size(GOLD, gold_spec)
            gold_precision = int(gold_spec.get("displayPrecision", 3))
            st.info(f"OANDA instrument: {gold_spec.get('name', 'XAU_USD')} · pip size: {gold_pip:g} · price precision: "
                    f"{gold_precision} decimals · unit precision: {gold_spec.get('tradeUnitsPrecision', 'account-defined')}")
        except Exception as exc:
            gold_spec, gold_pip = None, 0.01
            st.error(f"Could not verify Gold's OANDA contract settings: {exc}. Gold calculations are disabled until account metadata is available.")

        run_gold = st.button("Analyze Gold (M15 + H1 + H4)", type="primary", key="analyze_gold", disabled=gold_spec is None)
        if run_gold:
            client.clear_cache("candles")
            with st.spinner("Loading OANDA Gold candles and current bid/ask…"):
                try:
                    reqs = [(GOLD, "15min", 500, "MBA"), (GOLD, "1hour", 500, "M"), (GOLD, "4hour", 500, "M")]
                    data = client.candles_many(reqs, max_workers=3)
                    for req in reqs:
                        if isinstance(data[req], Exception):
                            raise data[req]
                    gold_quote = client.quote(GOLD, fresh=True)
                    price_increment = 10.0 ** (-int(gold_spec.get("displayPrecision", 3)))
                    ga = latest_gold_setup(data[reqs[0]], data[reqs[1]], data[reqs[2]], gold_pip, price_increment,
                                           sessions=filters.sessions)
                    if ga["Signal"] in (BUY, SELL):
                        spread = gold_quote["ask"] - gold_quote["bid"]
                        if spread_too_wide(spread, abs(ga["Entry"] - ga["Stop"]), filters.max_spread_frac):
                            ga["Signal"] = "WAIT"
                            ga["Blocked_by"] = f"Spread {spread / gold_pip:.1f} pips is too wide for this stop"
                            ga["Notes"].append(ga["Blocked_by"])
                        news_events, news_err = current_news_events()
                        if news_events and ga["Signal"] in (BUY, SELL):
                            ev = news_block(GOLD, datetime.now(timezone.utc), news_events, int(news_before), int(news_after))
                            if ev is not None:
                                ga["Signal"] = "WAIT"
                                ga["Blocked_by"] = f"News: {ev.currency} {ev.name} at {ev.time:%H:%M} UTC"
                                ga["Notes"].append(ga["Blocked_by"])
                    st.session_state["gold_analysis_state"] = {
                        "analysis": ga, "m15": data[reqs[0]], "quote": gold_quote, "spec": gold_spec, "pip": gold_pip,
                        "stamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                    }
                    st.session_state["gold_analysis_error"] = None
                except Exception as exc:
                    st.session_state["gold_analysis_error"] = str(exc)

        if st.session_state.get("gold_analysis_error"):
            st.error("Gold analysis failed: " + st.session_state["gold_analysis_error"])
        gold_state = st.session_state.get("gold_analysis_state")
        if gold_state:
            ga, quote, spec = gold_state["analysis"], gold_state["quote"], gold_state["spec"]
            gold_pip = gold_state["pip"]
            a, b, c, dcol = st.columns(4)
            a.metric("Gold signal", ga["Signal"])
            b.metric("Rule confluence", f"{ga['Score']}/100",
                     help="Rule-match score, not a probability. A signal needs every rule, so live signals always show 100.")
            c.metric("Live midpoint", fmt_price(GOLD, quote["mid"], spec))
            dcol.metric("Live spread", f"{(quote['ask'] - quote['bid']) / gold_pip:.1f} pips")
            st.caption(f"Analysis generated {gold_state['stamp']} · Last completed M15 candle: {ga['Candle_time']} · "
                       f"OANDA quote time: {quote.get('time', 'not supplied')}")
            t1, t2, t3 = st.columns(3)
            t1.metric("H4 trend", ga["H4 trend"])
            t2.metric("H1 trend", ga["H1 trend"])
            t3.metric("M15 RSI", f"{ga['RSI']:.1f}")
            if ga["Signal"] in (BUY, SELL):
                entry = float(ga["Entry"])
                executable = float(quote["ask"] if ga["Signal"] == BUY else quote["bid"])
                label, proximity, dist_pips = gold_entry_proximity(ga["Signal"], executable, entry, float(ga["ATR"]), gold_pip)
                st.subheader("Entry proximity")
                st.progress(int(proximity), text=f"{label} · {proximity:.0f}% proximity · {abs(dist_pips):.1f} pips from trigger")
                st.warning("The proximity percentage only measures distance to the planned trigger. It is not a probability of a winning trade.")
                x1, x2, x3, x4 = st.columns(4)
                x1.metric("Entry trigger", fmt_price(GOLD, entry, spec))
                x2.metric("Stop loss", fmt_price(GOLD, float(ga["Stop"]), spec))
                x3.metric("Target 1 · 2R", fmt_price(GOLD, float(ga["Target_1"]), spec))
                x4.metric("Target 2 · 3R", fmt_price(GOLD, float(ga["Target_2"]), spec))
                risk_move = abs(entry - float(ga["Stop"]))
                try:
                    conv = client.conversion_rate("USD", account_ccy)
                except Exception:
                    conv = None
                prec = units_precision(spec)
                units_est = units_for_risk(risk_cash, risk_move, conv, prec) if conv else None
                min_units = float(spec.get("minimumTradeSize", 1))
                z1, z2, z3 = st.columns(3)
                z1.metric("Risk budget", f"{risk_cash:,.2f} {account_ccy}")
                z2.metric("Approx. OANDA units", fmt_units(units_est, prec))
                z3.metric("Estimated risk at stop",
                          f"{risk_move * units_est * conv:,.2f} {account_ccy}" if units_est else "—")
                if conv is None:
                    st.warning(f"Could not convert USD to {account_ccy}, so no size is suggested.")
                elif units_est < min_units:
                    st.error(f"Calculated size is below OANDA's minimum trade size ({min_units:g} units). "
                             "Do not force a larger position; reduce risk or skip the setup.")
                st.caption("Gold P/L is price difference × units in USD, converted at the live rate. Financing, spread, "
                           "slippage and fees can change the realized result. Verify the order ticket before trading.")
                if st.button("＋ Save Gold setup to Trade Tracker", key="save_gold_setup", use_container_width=True):
                    try:
                        trade_id = save_trade(GOLD, ga["Signal"], entry, float(ga["Stop"]), float(ga["Target_1"]), gold_pip,
                                              max(10.0, float(ga["ATR_pips"]) * 0.5), "Gold specialist", "; ".join(ga["Notes"]),
                                              interval="15min", risk_cash=risk_cash, account_currency=account_ccy)
                        st.success(f"Gold setup saved · Trade ID {trade_id}")
                    except Exception as exc:
                        st.error(f"Could not save Gold setup: {exc}")
            elif ga.get("Base_signal") in (BUY, SELL):
                st.warning(f"A {ga['Base_signal']} setup formed but was blocked: {ga['Blocked_by']}.")
            else:
                st.warning("No Gold entry is confirmed. The specialist model requires H4/H1 agreement plus an M15 pullback, "
                           "momentum and candle confirmation. It is designed to say WAIT rather than force a trade.")
            st.markdown("**Why the model scored this setup**")
            for note in ga["Notes"]:
                st.write("• " + note)
            st.write(f"Nearby 20-candle support: `{fmt_price(GOLD, ga['Support'], spec)}` · resistance: "
                     f"`{fmt_price(GOLD, ga['Resistance'], spec)}` · M15 ATR: `{ga['ATR_pips']:.1f} OANDA pips`.")
            hist = gold_state["m15"].tail(120)
            fig = go.Figure(data=[go.Candlestick(x=hist.index, open=hist.open, high=hist.high, low=hist.low, close=hist.close, name="OANDA XAU/USD")])
            ind_gold = indicators(gold_state["m15"]).tail(120)
            if len(ind_gold):
                fig.add_trace(go.Scatter(x=ind_gold.index, y=ind_gold.EMA20, name="EMA20", line=dict(width=1.3)))
                fig.add_trace(go.Scatter(x=ind_gold.index, y=ind_gold.EMA50, name="EMA50", line=dict(width=1.3)))
            if ga["Signal"] in (BUY, SELL):
                for level, name in [(ga["Entry"], "Entry trigger"), (ga["Stop"], "Stop loss"), (ga["Target_1"], "Target 1"), (ga["Target_2"], "Target 2")]:
                    fig.add_hline(y=float(level), line_dash="dash", annotation_text=name)
            fig.update_layout(title="Gold · 15-minute completed candles", template="plotly_dark", height=560,
                              xaxis_rangeslider_visible=False, yaxis_title="USD per troy ounce")
            st.plotly_chart(fig, use_container_width=True, key="gold_specialist_chart")
            st.caption("This is a rule-based research tool, not a validated predictive edge. Test it in the Strategy Lab and on "
                       "OANDA practice before risking live funds.")


# ----------------------------------------------------------- position sizing
with tab_risk:
    st.subheader("How much should I trade? — position size calculator")
    pair = st.selectbox("Pair / instrument", ALL_INSTRUMENTS, key="size_pair")
    is_gold = pair == GOLD
    spec = None
    if client is not None:
        try:
            spec = client.instrument_spec(pair)
        except Exception as exc:
            st.caption(f"Instrument settings unavailable ({exc}); using standard pip size.")
    ps = pip_size(pair, spec)
    _, quote_ccy = split_pair(pair)
    conv = None
    if quote_ccy == account_ccy:
        conv = 1.0
    elif client is not None:
        try:
            conv = client.conversion_rate(quote_ccy, account_ccy)
        except Exception as exc:
            st.caption(f"Live conversion unavailable ({exc}).")
    if conv is None:
        conv = st.number_input(f"Exchange rate: 1 {quote_ccy} = ? {account_ccy}", min_value=0.000001, value=1.0,
                               format="%.6f", key=f"manual_conv_{quote_ccy}_{account_ccy}",
                               help="Enter the current rate. With an OANDA token this is filled in automatically.")
    else:
        st.caption(f"Pip size {ps:g} · 1 {quote_ccy} = {conv:.5f} {account_ccy} (live)" if quote_ccy != account_ccy
                   else f"Pip size {ps:g} · prices are quoted in your account currency")
    precision = units_precision(spec)

    st.markdown("#### Profit target and pip calculator")
    p1, p2, p3 = st.columns(3)
    with p1:
        if is_gold:
            calc_units = st.number_input("Position size (units = ounces)", min_value=1.0, value=10.0, step=1.0, key="pip_calc_units")
        else:
            calc_lots = st.number_input("Lot size", min_value=0.01, max_value=100.0, value=0.10, step=0.01, key="pip_calc_lots")
            calc_units = calc_lots * STANDARD_LOT
    with p2:
        calc_profit = st.number_input(f"Desired profit ({account_ccy})", min_value=1.0, max_value=1e7, value=200.0, step=10.0, key="pip_calc_profit")
    with p3:
        calc_sl = st.number_input("Stop loss (pips)", min_value=1.0, max_value=50000.0, value=50.0, step=1.0, key="pip_calc_sl")
    pv = pip_value(pair, calc_units, conv, spec)
    r1, r2, r3 = st.columns(3)
    r1.metric("Pip value", f"{pv:,.2f} {account_ccy}/pip")
    r2.metric("Pips for target", f"{calc_profit / pv:,.1f}" if pv > 0 else "—")
    r3.metric("Loss at stop", f"{calc_sl * pv:,.2f} {account_ccy}")
    st.caption(f"{calc_units:,.0f} units of {pair}: one pip ({ps:g}) is worth {ps * calc_units:,.4f} {quote_ccy}"
               + (f", or {pv:,.2f} {account_ccy}." if quote_ccy != account_ccy else "."))
    st.divider()

    st.markdown("#### Size a trade from your stop-loss")
    stop_pips = st.number_input("Distance from entry to stop-loss (pips)", min_value=0.1, max_value=50000.0,
                                value=200.0 if is_gold else 20.0, step=1.0,
                                key="size_stop_pips_gold" if is_gold else "size_stop_pips_fx")
    units = units_for_risk(risk_cash, stop_pips * ps, conv, precision)
    s1, s2, s3 = st.columns(3)
    s1.metric("Trade size (units)", fmt_units(units, precision))
    s2.metric("Standard lots" if not is_gold else "Ounces", f"{units / STANDARD_LOT:.3f}" if not is_gold else fmt_units(units, precision))
    s3.metric("Planned loss at stop", f"{stop_pips * ps * units * conv:,.2f} {account_ccy}")
    if spec and units < float(spec.get("minimumTradeSize", 1)):
        st.error(f"This is below OANDA's minimum trade size ({float(spec.get('minimumTradeSize', 1)):g} units). "
                 "Reduce the stop distance or skip the trade rather than risking more.")
    st.caption(f"Risking {risk_pct:.2f}% = {risk_cash:,.2f} {account_ccy}. Size is rounded down so the loss at the stop never "
               "exceeds your plan. Spread, slippage and financing are not included.")


# ---------------------------------------------------------- trade duration
with tab_duration:
    st.subheader("How long might I stay in this trade?")
    st.caption("Estimate a rough time range for price to travel from your entry to your take-profit target, "
               "using the target distance and the pair's usual movement per candle.")
    scan_choices = []
    for interval_key, interval_name in [("15min", "Intraday · 15-minute candles"), ("1day", "Swing · daily candles")]:
        for scanned in st.session_state.get(f"results_{interval_key}", []):
            if scanned.get("Signal") in (BUY, SELL) and np.isfinite(scanned.get("Entry", np.nan)):
                scan_choices.append({"label": f"{scanned['Pair']} · {scanned['Signal']} · {interval_name} · {scanned['Grade']} grade",
                                     "record": scanned, "interval_key": interval_key})
    use_scan = False
    if scan_choices:
        source = st.radio("Where should the numbers come from?", ["Use a setup from my latest scan", "Enter my own trade details"],
                          horizontal=True, key="duration_source")
        use_scan = source == "Use a setup from my latest scan"
    else:
        st.info("Run an intraday or swing scan first to use its suggested entry, target and typical movement automatically. "
                "You can also enter the numbers manually below.")

    if use_scan:
        selected_label = st.selectbox("Choose a scanned setup", [x["label"] for x in scan_choices], key="duration_scan_choice")
        selected_scan = next(x for x in scan_choices if x["label"] == selected_label)
        scanned = selected_scan["record"]
        d_pair = scanned["Pair"]
        timeframe_minutes = 15 if selected_scan["interval_key"] == "15min" else 1440
        timeframe_label = "15 minutes" if timeframe_minutes == 15 else "1 trading day"
        atr_pips = float(scanned["Typical_move_pips"])
        target_choice = st.radio("Which profit target should I estimate?", ["Target 1 (closer target)", "Target 2 (further target)"],
                                 horizontal=True, key="duration_target_choice")
        target_price = float(scanned["Target_1"] if target_choice.startswith("Target 1") else scanned["Target_2"])
        target_distance_pips = abs(target_price - float(scanned["Entry"])) / pip_size(d_pair)
        c1, c2, c3 = st.columns(3)
        c1.metric("Pair and direction", f"{d_pair} · {scanned['Signal']}")
        c2.metric("Entry price", fmt_price(d_pair, float(scanned["Entry"])))
        c3.metric("Target price", fmt_price(d_pair, target_price))
        st.caption(f"Using {timeframe_label} candles. The scanner's recent usual movement is {atr_pips:.1f} pips per candle. "
                   f"Target distance: {target_distance_pips:.1f} pips.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            d_pair = st.selectbox("Currency pair", ALL_INSTRUMENTS, index=0, key="duration_pair")
            timeframe_options = {"5 minutes": 5, "15 minutes": 15, "30 minutes": 30, "1 hour": 60, "4 hours": 240, "1 trading day": 1440}
            timeframe_label = st.selectbox("Chart candle size", list(timeframe_options), index=1, key="duration_timeframe")
            timeframe_minutes = timeframe_options[timeframe_label]
        with c2:
            target_distance_pips = st.number_input("Distance from entry to profit target (pips)", min_value=0.1, max_value=10000.0,
                                                   value=30.0, step=1.0, key="duration_target_pips",
                                                   help="For example, entry 1.0800 and target 1.0830 on EUR/USD is 30 pips.")
            atr_pips = st.number_input("Usual price movement per candle (pips)", min_value=0.1, max_value=5000.0, value=8.0,
                                       step=0.5, key="duration_typical_move",
                                       help="Use the scanner's 'usual movement per candle' value where available.")

    st.markdown("#### How the estimate is calculated")
    st.write("A market moves back and forth, so it will not travel toward your target on every candle. The calculator shows three "
             "planning scenarios: slower progress (25% of usual movement), middle (50%), and faster (75%). These are assumptions, not probabilities.")

    def describe_holding_time(bars: float, candle_minutes: int) -> str:
        if candle_minutes == 1440:
            return f"{bars:.1f} trading days ({bars:.1f} daily candles)"
        total_hours = bars * candle_minutes / 60
        if total_hours < 1:
            return f"about {bars * candle_minutes:.0f} minutes ({bars:.1f} candles)"
        if total_hours < 24:
            return f"about {total_hours:.1f} trading hours ({bars:.1f} candles)"
        return f"about {total_hours / 24:.1f} 24-hour trading periods ({bars:.1f} candles)"

    if atr_pips <= 0 or target_distance_pips <= 0:
        st.error("Enter a target distance and usual candle movement greater than zero.")
    else:
        slow_bars = target_distance_pips / (atr_pips * 0.25)
        middle_bars = target_distance_pips / (atr_pips * 0.50)
        fast_bars = target_distance_pips / (atr_pips * 0.75)
        m1, m2, m3 = st.columns(3)
        m1.metric("Faster-market scenario", describe_holding_time(fast_bars, timeframe_minutes))
        m2.metric("Middle planning estimate", describe_holding_time(middle_bars, timeframe_minutes))
        m3.metric("Slower-market scenario", describe_holding_time(slow_bars, timeframe_minutes))
        st.success(f"A practical planning range is roughly {describe_holding_time(fast_bars, timeframe_minutes)} to "
                   f"{describe_holding_time(slow_bars, timeframe_minutes)}. The middle scenario is "
                   f"{describe_holding_time(middle_bars, timeframe_minutes)}.")
        st.markdown("#### Set a time-based review point")
        default_review_bars = 16 if timeframe_minutes <= 15 else (8 if timeframe_minutes <= 60 else (6 if timeframe_minutes <= 240 else 5))
        review_bars = st.number_input(f"After how many {timeframe_label} candles should I review the trade if neither target nor stop has been reached?",
                                      min_value=1, max_value=500, value=default_review_bars, step=1, key="duration_review_bars")
        st.info("Review reminder: " + describe_holding_time(float(review_bars), timeframe_minutes) +
                ". At that point, check whether the original reason for entering still holds. This is a review point, not an instruction to close automatically.")
    st.warning("This calculator cannot know how long a trade will actually take. Price may reach the stop-loss first, move sideways, "
               "or never reach the target. Weekends are excluded from 'trading' time, but news, spreads and changing volatility can make "
               "the actual holding time longer or shorter.")


# ---------------------------------------------------------- prediction engine
with tab_prediction:
    st.subheader("Pro prediction chart engine")
    st.caption("Candlestick history, a central statistical projection, an expanding scenario range, and a walk-forward check of the same model.")
    if client is None:
        st.warning("Add your OANDA API token in the sidebar (or switch on Demo mode) to use the prediction engine.")
    else:
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            pred_pair = st.selectbox("Prediction instrument", ALL_INSTRUMENTS, index=0, key="prediction_pair")
        with pc2:
            pred_tf_label = st.selectbox("Prediction timeframe", ["15-minute", "1-hour", "4-hour", "Daily"], key="prediction_tf")
            pred_interval = {"15-minute": "15min", "1-hour": "1hour", "4-hour": "4hour", "Daily": "1day"}[pred_tf_label]
        with pc3:
            pred_horizon = st.slider("Projection length (candles)", 4, 24, 12, key="prediction_horizon")
        st.info("The projection is a scenario tool, not a guaranteed price target or a trade signal. It does not place orders.")
        if st.button("Generate pro projection", type="primary", key="generate_projection"):
            with st.spinner("Loading completed OANDA candles and validating the model…"):
                try:
                    projection_raw = client.candles(pred_pair, pred_interval, 1500, "M")
                    projection_result = projection_model(projection_raw, pred_horizon)
                    pred_spec = client.instrument_spec(pred_pair) if pred_pair == GOLD else None
                    st.session_state["latest_projection"] = {
                        "pair": pred_pair, "interval": pred_interval, "raw": projection_raw,
                        "result": projection_result, "pip": pip_size(pred_pair, pred_spec),
                    }
                    st.session_state["projection_error"] = None
                except Exception as exc:
                    st.session_state["projection_error"] = str(exc)
        if st.session_state.get("projection_error"):
            st.error("Projection could not be generated: " + st.session_state["projection_error"])
        projection_state = st.session_state.get("latest_projection")
        if projection_state:
            f = projection_state["result"]
            st.caption(f"Latest projection: {projection_state['pair']} · {INTERVAL_LABEL[projection_state['interval']]} candles · "
                       f"based on {len(projection_state['raw'])} completed candles")
            if projection_state["pair"] != pred_pair or projection_state["interval"] != pred_interval:
                st.warning("The displayed projection belongs to the last generated pair/timeframe. Press Generate pro projection to refresh it.")
            prediction_pip = projection_state["pip"]
            m1, m2 = st.columns(2)
            m1.metric("Last completed close", fmt_price(projection_state["pair"], f["price"]))
            m2.metric("ATR per candle", f"{f['atr'] / prediction_pip:.1f} pips")
            st.plotly_chart(build_projection_chart(projection_state["raw"], f, projection_state["pair"], projection_state["interval"]),
                            use_container_width=True, key="prediction_chart")
            show_projection_metrics(f, prediction_pip)
            st.caption("The shaded band is an ATR-scaled scenario range, not a confidence interval; band coverage shows how often "
                       "price actually finished inside it. Validation ignores spread, slippage, news and execution.")


# ---------------------------------------------------------- saved trades
def default_units_for(t: dict):
    """Suggested units for a saved idea from its stop distance and the saved (or current) risk."""
    if client is None or t.get("stop") is None:
        return None
    try:
        units, _, _ = suggest_units(client, t["pair"], abs(float(t["planned_entry"]) - float(t["stop"])),
                                    float(t.get("risk_cash") or risk_cash), account_ccy)
        return units
    except Exception:
        return None


def render_trade_cards(trades: list[dict], force_fresh: bool):
    live_quotes, quote_error = {}, None
    open_pairs = sorted({t["pair"] for t in trades if t["status"] != "CLOSED"})
    if client is not None and open_pairs:
        try:
            live_quotes = client.quotes(open_pairs, fresh=force_fresh)
        except Exception as exc:
            quote_error = str(exc)
    for t in trades:
        with st.container(border=True):
            quote = live_quotes.get(t["pair"])
            status = t["status"]
            result = evaluate_trade(t, quote) if quote and status != "CLOSED" else None
            if result and result["new_status"]:
                update_trade(t["id"], status=result["new_status"])
                status = t["status"] = result["new_status"]
            title_cols = st.columns([2, 1, 1, 1])
            title_cols[0].markdown(f"**#{t['id']} · {t['pair']} · {t['direction']}**")
            title_cols[1].metric("Status", status.replace("_", " "))
            title_cols[2].metric("Planned entry", fmt_price(t["pair"], t["planned_entry"]))
            title_cols[3].metric("Target", fmt_price(t["pair"], t["target"]) if t["target"] is not None else "—")
            quote_ccy = split_pair(t["pair"])[1]
            conv = None
            if quote:
                st.caption(f"OANDA quote: bid {fmt_price(t['pair'], quote['bid'])} · ask {fmt_price(t['pair'], quote['ask'])} · "
                           f"updated {quote.get('time', 'time unavailable')}")
                if status in WATCHING_STATUSES:
                    st.progress(int(result["pct"]), text=f"Entry proximity: {result['pct']:.0f}% · {result['label']} · "
                                                         f"{result['distance_pips']:.1f} pips away")
                    if result["label"].startswith("Entry level passed"):
                        st.warning("The planned entry level has been crossed. Re-check the setup rather than chasing price.")
                    elif result["label"] == "At planned entry":
                        st.success("Price is at the planned entry.")
                    elif result["pct"] >= 75:
                        st.success("Price is close to the planned entry zone.")
                elif status == "OPEN" and t["actual_entry"] is not None and float(t["units"]) > 0:
                    exit_px = exit_side_price(t["direction"], quote)
                    sign = 1 if t["direction"] == BUY else -1
                    pnl_q = (exit_px - float(t["actual_entry"])) * float(t["units"]) * sign
                    pips_now = (exit_px - float(t["actual_entry"])) / float(t["pip_size"]) * sign
                    try:
                        conv = client.conversion_rate(quote_ccy, account_ccy)
                    except Exception:
                        conv = None
                    pm1, pm2, pm3 = st.columns(3)
                    pm1.metric("Unrealized P/L", f"{pnl_q * conv:+,.2f} {account_ccy}" if conv else f"{pnl_q:+,.2f} {quote_ccy}")
                    pm2.metric("Move since entry", f"{pips_now:+.1f} pips")
                    if t["stop"] is not None and abs(float(t["actual_entry"]) - float(t["stop"])) > 0:
                        r_now = sign * (exit_px - float(t["actual_entry"])) / abs(float(t["actual_entry"]) - float(t["stop"]))
                        pm3.metric("Open result", f"{r_now:+.2f}R")
                    for kind, message in result["events"]:
                        if kind == "stop_touched":
                            st.error(message)
                        else:
                            st.success(message)
            elif quote_error and status != "CLOSED":
                st.warning(f"Live quote unavailable: {quote_error}")
            elif status == "CLOSED":
                r = trade_r_multiple(t)
                pnl_text = (f" · P/L {t['pnl_account']:+,.2f} {t.get('account_currency') or ''}"
                            if t.get("pnl_account") is not None else "")
                st.caption("Closed trade journal record" + (f" · result {r:+.2f}R" if r is not None else "") + pnl_text)
            else:
                st.caption("Enter an OANDA token and refresh to see the live price and entry distance.")

            st.caption(f"Source: {t['source']} · Saved: {t['created_at']} · Notes: {t['notes'] or '—'}")
            if status in WATCHING_STATUSES:
                suggested = default_units_for(t)
                is_gold_trade = t["pair"] == GOLD
                with st.form(f"open_trade_form_{t['id']}"):
                    oc1, oc2, oc3 = st.columns(3)
                    with oc1:
                        actual_fill = st.number_input("Actual fill price", min_value=0.000001, value=float(t["planned_entry"]),
                                                      format="%.6f", key=f"fill_{t['id']}")
                    with oc2:
                        default_units = float(suggested) if suggested else (1.0 if is_gold_trade else 1000.0)
                        actual_units = st.number_input("Position units (not lots)", min_value=0.0, value=default_units,
                                                       step=1.0 if is_gold_trade else 1000.0, key=f"units_{t['id']}")
                        st.caption(f"Pre-filled from your risk settings ({float(t.get('risk_cash') or risk_cash):,.2f} "
                                   f"{t.get('account_currency') or account_ccy} at the stop). Use the exact units from OANDA."
                                   if suggested else "Use the exact units shown by OANDA. 1 Gold unit = 1 ounce.")
                    with oc3:
                        actual_notes = st.text_input("Update notes", value=t["notes"] or "", key=f"notes_{t['id']}")
                    if st.form_submit_button("Mark as OPEN (record actual fill)"):
                        if actual_units <= 0:
                            st.error("Enter position units greater than zero.")
                        else:
                            update_trade(t["id"], status="OPEN", actual_entry=float(actual_fill), units=float(actual_units),
                                         opened_at=datetime.now(timezone.utc).isoformat(), notes=actual_notes)
                            st.session_state["tracker_flash"] = f"Trade #{t['id']} marked OPEN. No order was sent to OANDA."
                            st.rerun()
            elif status == "OPEN":
                with st.form(f"close_trade_form_{t['id']}"):
                    exit_default = exit_side_price(t["direction"], quote) if quote else float(t["actual_entry"] or t["planned_entry"])
                    close_price = st.number_input("Exit price when closing", min_value=0.000001, value=float(exit_default),
                                                  format="%.6f", key=f"exit_{t['id']}")
                    if st.form_submit_button("Close and journal this trade"):
                        pnl_acc = None
                        try:
                            c = conv if conv else client.conversion_rate(quote_ccy, account_ccy) if client else None
                            if c and t["actual_entry"] is not None:
                                pnl_acc = pnl_account(t["direction"], float(t["actual_entry"]), float(close_price), float(t["units"]), c)
                        except Exception:
                            pnl_acc = None
                        update_trade(t["id"], status="CLOSED", exit_price=float(close_price),
                                     closed_at=datetime.now(timezone.utc).isoformat(), pnl_account=pnl_acc,
                                     account_currency=account_ccy)
                        st.session_state["tracker_flash"] = f"Trade #{t['id']} closed in the journal. No order was sent to OANDA."
                        st.rerun()
            if st.button("Delete saved record", key=f"delete_trade_{t['id']}"):
                delete_trade(t["id"])
                st.session_state["tracker_flash"] = f"Trade #{t['id']} deleted."
                st.rerun()


with tab_tracker:
    st.subheader("Saved Trades & Live Trade Tracker")
    st.caption("Save scanner ideas, monitor entry distance, record actual fills, track open P/L and keep a trade journal. "
               "Saving a setup never places an OANDA order.")
    flash = st.session_state.pop("tracker_flash", None)
    if flash:
        st.success(flash)
    db_error = None
    try:
        init_db()
        trades = get_trades()
    except Exception as exc:
        trades, db_error = [], str(exc)
        st.error(f"Trade database could not be opened: {exc}. Check that the app's storage directory is writable or "
                 "set TRADES_DB_PATH to a persistent volume.")

    with st.expander("＋ Add a trade manually", expanded=not bool(trades) and db_error is None):
        with st.form("manual_trade_form", clear_on_submit=True):
            mc1, mc2, mc3 = st.columns(3)
            with mc1:
                manual_pair = st.selectbox("Instrument", ALL_INSTRUMENTS, key="manual_pair")
                manual_direction = st.selectbox("Direction", [BUY, SELL], key="manual_direction")
            with mc2:
                manual_entry = st.number_input("Planned entry price", min_value=0.0, value=0.0, format="%.6f", key="manual_entry")
                manual_stop = st.number_input("Stop-loss price", min_value=0.0, value=0.0, format="%.6f", key="manual_stop")
            with mc3:
                manual_target = st.number_input("Take-profit price", min_value=0.0, value=0.0, format="%.6f", key="manual_target")
                manual_zone = st.number_input("Entry proximity zone (pips)", min_value=0.1, max_value=10000.0, value=10.0, step=1.0, key="manual_zone")
            manual_notes = st.text_input("Reason / notes", key="manual_notes")
            if st.form_submit_button("Save trade idea", type="primary", disabled=db_error is not None):
                try:
                    manual_spec = client.instrument_spec(manual_pair) if (manual_pair == GOLD and client is not None) else None
                    if min(manual_entry, manual_stop, manual_target) <= 0:
                        st.error("Enter positive entry, stop-loss and take-profit prices.")
                    elif manual_direction == BUY and not (manual_stop < manual_entry < manual_target):
                        st.error("For a BUY, use Stop < Entry < Target.")
                    elif manual_direction == SELL and not (manual_target < manual_entry < manual_stop):
                        st.error("For a SELL, use Target < Entry < Stop.")
                    else:
                        tid = save_trade(manual_pair, manual_direction, manual_entry, manual_stop, manual_target,
                                         pip_size(manual_pair, manual_spec), manual_zone, "Manual", manual_notes,
                                         risk_cash=risk_cash, account_currency=account_ccy)
                        st.session_state["tracker_flash"] = f"Saved trade idea #{tid}."
                        st.rerun()
                except Exception as exc:
                    st.error(f"Could not save trade: {exc}")

    if db_error is None:
        trades = get_trades()
    sm1, sm2, sm3 = st.columns(3)
    sm1.metric("Watching setups", sum(t["status"] in WATCHING_STATUSES for t in trades))
    sm2.metric("Open trades", sum(t["status"] == "OPEN" for t in trades))
    sm3.metric("Closed trades", sum(t["status"] == "CLOSED" for t in trades))
    if trades:
        st.download_button("Download full saved-trades backup (CSV)", pd.DataFrame(trades).to_csv(index=False).encode("utf-8"),
                           file_name="forex_all_saved_trades.csv", mime="text/csv", key="download_all_saved_trades")

    active = [t for t in trades if t["status"] in WATCHING_STATUSES + ("OPEN",)]
    if len(active) >= 2:
        with st.expander("Combined exposure of watching and open trades"):
            st.dataframe(currency_exposure([(t["pair"], t["direction"], 1.0) for t in active]),
                         use_container_width=True, hide_index=True)
            st.caption("Each trade counts as 1R. A currency at ±2R or more means several trades are really the same bet.")

    refresh_col, auto_col, note_col = st.columns([1, 1, 2])
    with refresh_col:
        refresh_trades = st.button("↻ Refresh live prices", type="primary", key="refresh_saved_trades")
    with auto_col:
        can_fragment = hasattr(st, "fragment")
        auto_refresh = st.checkbox("Auto-refresh every 30 s", key="tracker_auto_refresh", disabled=not can_fragment,
                                   help=None if can_fragment else "Needs Streamlit 1.37 or newer.")
    with note_col:
        st.caption("Prices update while this page is open. For alerts while it is closed, run `alerts_worker.py` (see README).")

    if not trades:
        st.info("No trades saved yet. Use 'Save this setup' on a scanner pick, 'Save Gold setup', or add a trade manually.")
    elif auto_refresh and can_fragment:
        @st.fragment(run_every=30)
        def _auto_cards():
            render_trade_cards(get_trades(), force_fresh=True)
        _auto_cards()
    else:
        render_trade_cards(trades, force_fresh=bool(refresh_trades))

    closed = [t for t in trades if t["status"] == "CLOSED" and t["actual_entry"] is not None and t["exit_price"] is not None
              and float(t["units"]) > 0]
    if closed:
        st.subheader("Closed-trade journal")
        journal_rows = []
        for t in closed:
            ccy = split_pair(t["pair"])[1]
            pnl_q = (float(t["exit_price"]) - float(t["actual_entry"])) * float(t["units"]) * (1 if t["direction"] == BUY else -1)
            r = trade_r_multiple(t)
            journal_rows.append({"ID": t["id"], "Instrument": t["pair"], "Direction": t["direction"], "Units": t["units"],
                                 "Entry": t["actual_entry"], "Exit": t["exit_price"], "Result (R)": round(r, 2) if r is not None else None,
                                 "P/L (quote ccy)": round(pnl_q, 2), "Quote ccy": ccy,
                                 "P/L (account)": round(t["pnl_account"], 2) if t.get("pnl_account") is not None else None,
                                 "Account ccy": t.get("account_currency"), "Source": t["source"], "Notes": t["notes"]})
        journal_df = pd.DataFrame(journal_rows)
        st.dataframe(journal_df, use_container_width=True, hide_index=True)
        st.download_button("Download trade journal CSV", journal_df.to_csv(index=False).encode("utf-8"),
                           file_name="forex_trade_journal.csv", mime="text/csv", key="download_journal")

        st.subheader("Live results vs backtest")
        stats = journal_stats(trades)
        bt = backtest_expectancy_by_source()
        if not stats.empty:
            stats["Backtest expectancy (R)"] = stats["Source"].map(lambda s: round(bt[s]["expectancy_R"], 2) if s in bt else None)
            stats["Backtest trades"] = stats["Source"].map(lambda s: bt[s]["trades"] if s in bt else None)
            st.dataframe(stats, use_container_width=True, hide_index=True)
            st.caption("R = result divided by the planned risk (actual fill to planned stop). Backtest figures are the trade-weighted "
                       "latest Strategy Lab run per pair for that scanner. With fewer than ~30 live trades the comparison is mostly noise. "
                       "Live expectancy far below the backtest suggests costs, execution or discipline differ from the simulation.")
        else:
            st.info("Closed trades need a stop-loss to be measured in R.")


# ---------------------------------------------------------- Strategy Lab
with tab_lab:
    st.subheader("Historical backtesting & strategy validation")
    st.caption("Tests the same rule functions the scanners use, on completed OANDA candles. With bid/ask history, buys fill at "
               "the ask and close at the bid (sells the reverse), so the real historical spread is included.")
    if client is None:
        st.warning("Add your OANDA API token in the sidebar (or switch on Demo mode) to load historical candles for backtesting.")
    else:
        bl1, bl2, bl3 = st.columns(3)
        with bl1:
            bt_instrument = st.selectbox("Instrument", ALL_INSTRUMENTS, key="bt_instrument")
        with bl2:
            bt_bars = st.selectbox("History depth", [1000, 2000, 5000, 10000, 20000], index=2,
                                   format_func=lambda v: f"{v:,} completed candles", key="bt_bars",
                                   help="More than 5,000 candles are downloaded in several requests.")
        with bl3:
            bt_rr = st.select_slider("Take-profit target", options=[1.5, 2.0, 2.5, 3.0], value=2.0, format_func=lambda v: f"{v:g}R", key="bt_rr")
        is_gold_bt = bt_instrument == GOLD
        bcost1, bcost2, bcost3 = st.columns(3)
        with bcost1:
            bt_spread = st.number_input("Assumed spread if bid/ask history is missing (pips)", min_value=0.0, max_value=500.0,
                                        value=20.0 if is_gold_bt else 1.5, step=0.5, key="bt_spread")
        with bcost2:
            bt_slippage = st.number_input("Slippage per side (pips)", min_value=0.0, max_value=100.0,
                                          value=2.0 if is_gold_bt else 0.2, step=0.1, key="bt_slippage")
        with bcost3:
            bt_commission = st.number_input("Round-turn commission (pip equivalent)", min_value=0.0, max_value=100.0, value=0.0,
                                            step=0.1, key="bt_commission")
        bmore1, bmore2, bmore3 = st.columns(3)
        with bmore1:
            bt_risk_cash = st.number_input(f"Cash risk per trade ({account_ccy})", min_value=1.0, max_value=100000.0,
                                           value=float(max(1.0, risk_cash)), step=1.0, key="bt_risk_cash")
        with bmore2:
            bt_hold = st.number_input("Maximum holding candles", min_value=2, max_value=500, value=64 if is_gold_bt else 48,
                                      step=1, key="bt_hold")
        with bmore3:
            bt_holdout = st.slider("Recent holdout sample", min_value=20, max_value=50, value=30, step=5, format="%d%%", key="bt_holdout")
        use_filters = st.checkbox("Apply the sidebar signal filters (higher timeframe, sessions, spread)", value=True, key="bt_use_filters",
                                  help="Untick to see how the raw rules perform, then compare.")
        bt_filters = filters if use_filters else SignalFilters(require_htf=False, sessions=(), max_spread_frac=None)
        if is_gold_bt:
            bt_interval, bt_interval_label = "15min", "M15 entries · H1/H4 filters"
            st.info("Gold uses the dedicated model: completed H4/H1 trend agreement, M15 pullback/rejection confirmation, then a "
                    "stop-entry trigger. The session and spread filters apply; the H4/H1 trend filter is always part of this model.")
        else:
            tf_label = st.selectbox("FX strategy timeframe", ["15-minute", "1-hour", "4-hour", "Daily"], index=0, key="bt_interval_label")
            bt_interval = {"15-minute": "15min", "1-hour": "1hour", "4-hour": "4hour", "Daily": "1day"}[tf_label]
            bt_interval_label = tf_label
            st.info(f"FX test: {filters_summary(bt_interval) if use_filters else 'raw rules, no filters'}. "
                    "Signal candle must close before entry at the next candle open. The first 200 candles only warm up EMA200.")
        st.warning("Backtests are estimates, not guarantees. OHLC bars cannot show whether stop or target traded first in a candle; "
                   "the simulator assumes the stop. The news filter cannot be backtested, because historical release times are not loaded.")
        if st.button("Run historical backtest", type="primary", key="run_strategy_backtest"):
            try:
                client.clear_cache("candles")
                with st.spinner("Downloading completed OANDA candles and simulating trades…"):
                    if is_gold_bt:
                        spec_bt = client.instrument_spec(GOLD)
                        pip_bt = pip_size(GOLD, spec_bt)
                        increment_bt = 10.0 ** (-int(spec_bt.get("displayPrecision", 3)))
                        reqs = [(GOLD, "15min", bt_bars, "MBA"),
                                (GOLD, "1hour", htf_count_for(bt_bars, "15min", "1hour"), "M"),
                                (GOLD, "4hour", htf_count_for(bt_bars, "15min", "4hour"), "M")]
                        data = client.candles_many(reqs, max_workers=3)
                        for req in reqs:
                            if isinstance(data[req], Exception):
                                raise data[req]
                        bt_result = backtest_gold_mtf(data[reqs[0]], data[reqs[1]], data[reqs[2]], pip_bt, increment_bt,
                                                      sessions=bt_filters.sessions, max_spread_frac=bt_filters.max_spread_frac,
                                                      reward_risk=float(bt_rr), max_hold_bars=int(bt_hold),
                                                      assumed_spread_pips=float(bt_spread), slippage_per_side_pips=float(bt_slippage),
                                                      commission_round_turn_pips=float(bt_commission), risk_cash=float(bt_risk_cash))
                        bars_loaded = len(data[reqs[0]])
                        source_key = "Gold specialist"
                    else:
                        raw_bt = client.candles(bt_instrument, bt_interval, bt_bars, "MBA")
                        htf_states = None
                        if bt_filters.require_htf:
                            htf_iv = HTF_FOR[bt_interval]
                            htf_raw = client.candles(bt_instrument, htf_iv, htf_count_for(bt_bars, bt_interval, htf_iv), "M")
                            htf_states = trend_states(htf_raw, htf_iv)
                        pip_bt = pip_size(bt_instrument)
                        bt_result = backtest_fx_rules(raw_bt, bt_instrument, pip_bt, bt_interval, rules, htf_states, bt_filters,
                                                      reward_risk=float(bt_rr), max_hold_bars=int(bt_hold),
                                                      assumed_spread_pips=float(bt_spread), slippage_per_side_pips=float(bt_slippage),
                                                      commission_round_turn_pips=float(bt_commission), risk_cash=float(bt_risk_cash))
                        bars_loaded = len(raw_bt)
                        source_key = SOURCE_FOR_INTERVAL.get(bt_interval, f"FX {bt_interval_label}")
                    bt_split = split_backtest_results(bt_result, float(bt_holdout) / 100.0, risk_cash=float(bt_risk_cash))
                    settings = {"rr": bt_rr, "spread": bt_spread, "slippage": bt_slippage, "commission": bt_commission,
                                "risk": bt_risk_cash, "hold": int(bt_hold), "filters": use_filters,
                                "htf": bt_filters.require_htf, "sessions": list(bt_filters.sessions),
                                "max_spread_frac": bt_filters.max_spread_frac}
                    if not client.is_demo:
                        save_backtest_run(source_key, bt_instrument, bt_interval_label, bt_result["summary"],
                                          bt_split["holdout"]["expectancy_R"], json.dumps(settings))
                    st.session_state["strategy_lab_error"] = None
                    st.session_state["strategy_lab_result"] = {
                        "result": bt_result, "split": bt_split,
                        "meta": {"pair": bt_instrument, "timeframe": bt_interval_label, "bars": bars_loaded, "pip": pip_bt},
                        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "settings": settings}
            except Exception as exc:
                st.session_state["strategy_lab_error"] = str(exc)
                st.session_state.pop("strategy_lab_result", None)
        if st.session_state.get("strategy_lab_error"):
            st.error("Backtest failed: " + st.session_state["strategy_lab_error"])
        lab_state = st.session_state.get("strategy_lab_result")
        if lab_state:
            res, split, meta, s = lab_state["result"], lab_state["split"], lab_state["meta"], lab_state["settings"]
            st.markdown(f"**{meta['pair']} · {meta['timeframe']} · {meta['bars']:,} completed candles · {res['strategy']}**")
            fills = ("real OANDA bid/ask prices (spread included)" if res.get("bid_ask")
                     else f"mid prices + assumed {s['spread']} pip spread")
            st.caption(f"Run: {lab_state['run_at']} · Fills: {fills} · target {s['rr']}R · slippage {s['slippage']} pips/side · "
                       f"filters {'on' if s['filters'] else 'off'} · risk {s['risk']:.2f} {account_ccy} per trade.")
            allm = split["all"]
            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Trades", allm["trades"])
            m2.metric("Win rate", f"{allm['win_rate']:.1f}%" if allm["win_rate"] is not None else "—")
            pf = allm["profit_factor"]
            m3.metric("Profit factor", "∞" if pf == float("inf") else (f"{pf:.2f}" if pf is not None else "—"))
            m4.metric("Expectancy", f"{allm['expectancy_R']:+.2f}R" if allm["expectancy_R"] is not None else "—")
            m5.metric("Max drawdown", f"{allm['max_drawdown_R']:.2f}R")
            m6.metric("Avg spread paid", f"{allm['avg_spread_pips']:.1f} pips" if allm.get("avg_spread_pips") is not None else "—")
            if res.get("skipped_spread"):
                st.caption(f"{res['skipped_spread']} signal(s) skipped because the spread at entry was too wide.")
            dev, test = split["development"], split["holdout"]
            st.subheader("Chronological holdout check")
            hc1, hc2, hc3, hc4 = st.columns(4)
            hc1.metric("Earlier sample trades", dev["trades"])
            hc2.metric("Earlier expectancy", f"{dev['expectancy_R']:+.2f}R" if dev["expectancy_R"] is not None else "—")
            hc3.metric("Recent holdout trades", test["trades"])
            hc4.metric("Recent holdout expectancy", f"{test['expectancy_R']:+.2f}R" if test["expectancy_R"] is not None else "—")
            if test["trades"] < 20:
                st.warning("The recent holdout has fewer than 20 trades. Treat its statistics as very uncertain; load more history.")
            elif test["expectancy_R"] is not None and test["expectancy_R"] <= 0:
                st.error("The recent holdout did not show positive expectancy after costs. Do not treat this configuration as validated.")
            elif test["expectancy_R"] is not None:
                st.success("The recent holdout has positive historical expectancy after costs. Encouraging, not proof of future profitability.")
            st.caption(f"Holdout starts at {split['cutoff']} when trades are available. The split is chronological.")
            if res["trades"]:
                tdf = pd.DataFrame(res["trades"])
                tdf["cumulative_R"] = tdf["net_R"].cumsum()
                eqfig = go.Figure()
                eqfig.add_trace(go.Scatter(x=tdf["exit_time"], y=tdf["cumulative_R"], mode="lines+markers", name="Net cumulative R"))
                eqfig.update_layout(title="Historical trade sequence · cumulative net R", template="plotly_dark", height=360,
                                    xaxis_title="Exit time", yaxis_title="Cumulative R", margin=dict(l=15, r=15, t=55, b=15))
                st.plotly_chart(eqfig, use_container_width=True, key="strategy_lab_equity")
                show_cols = ["signal_time", "entry_time", "exit_time", "direction", "entry", "stop", "target", "exit", "exit_reason",
                             "spread_pips_at_entry", "gross_pips", "cost_pips", "net_pips", "net_R"]
                st.dataframe(tdf[show_cols], use_container_width=True, hide_index=True)
                st.download_button("Download backtest trades (CSV)", tdf.to_csv(index=False).encode("utf-8"),
                                   file_name=f"{meta['pair'].replace('/', '_')}_backtest.csv", mime="text/csv", key="download_backtest_trades")
            else:
                st.info("No trades met all rules in this historical sample. That is a valid outcome; the system should not force trades.")
            with st.expander("How to interpret the results"):
                st.markdown("""
                - **Win rate:** share of simulated trades with positive net R after costs.
                - **Profit factor:** total positive R divided by the absolute total negative R.
                - **Expectancy:** average net R per trade. Positive is better; zero or negative is not a demonstrated edge.
                - **Maximum drawdown:** largest peak-to-trough decline in cumulative R.
                - **1R:** the initial stop distance. Dollar results assume the same cash risk on every trade and do not compound.
                - **Costs:** with bid/ask history the spread you would really have paid is built into every fill; slippage and commission are your assumptions.
                - **Limitations:** OHLC-only tests cannot reconstruct intrabar tick order, rejected orders, financing, or news execution. Same-bar stop/target conflicts are treated pessimistically.
                """)
        try:
            runs = latest_backtest_runs()
        except Exception:
            runs = pd.DataFrame()
        if not runs.empty:
            with st.expander("Saved backtest history (latest run per scanner and pair)"):
                st.dataframe(runs[["source_key", "pair", "timeframe", "trades", "expectancy_r", "win_rate", "holdout_expectancy_r", "run_at"]],
                             use_container_width=True, hide_index=True)
                st.caption("These feed the 'Live results vs backtest' comparison in Saved trades. Demo-mode runs are not saved.")


st.divider()
st.markdown("""
<div class="note">
<b>Important:</b> The A/B/C/D grade is a setup-strength score, not a win probability. Forex is leveraged and can lose more quickly than expected.
Spreads are checked live and taken from OANDA's bid/ask history in backtests, but swaps, commissions and execution slippage are still estimates,
and the news filter only covers the releases your Narwhal plan returns.
Market prices and spreads are specific to OANDA and may differ from other brokers. Check the selected account environment and confirm prices before trading.
The scanner reads OANDA market data only; it does not place, modify or close orders.
</div>
""", unsafe_allow_html=True)
