"""Telegram and e-mail notifications."""
from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage

import requests

ALERT_SETTING_NAMES = ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID", "SMTP_HOST", "SMTP_PORT",
                       "SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL_TO"]


def load_alert_config(get_setting=None) -> dict:
    """Environment variables first, then values saved in the app's settings table."""
    cfg = {}
    for name in ALERT_SETTING_NAMES:
        value = os.environ.get(name, "")
        if not value and get_setting is not None:
            value = get_setting(name)
        cfg[name] = (value or "").strip()
    return cfg


def channels_configured(cfg: dict) -> list[str]:
    out = []
    if cfg.get("TELEGRAM_BOT_TOKEN") and cfg.get("TELEGRAM_CHAT_ID"):
        out.append("telegram")
    if cfg.get("SMTP_HOST") and cfg.get("ALERT_EMAIL_TO"):
        out.append("email")
    return out


def send_telegram(bot_token: str, chat_id: str, text: str, timeout: float = 15.0) -> None:
    r = requests.post(f"https://api.telegram.org/bot{bot_token}/sendMessage",
                      json={"chat_id": chat_id, "text": text[:4000], "disable_web_page_preview": True},
                      timeout=timeout)
    if not r.ok:
        raise RuntimeError(f"Telegram send failed ({r.status_code}): {r.text[:300]}")


def send_email(cfg: dict, subject: str, body: str, timeout: float = 20.0) -> None:
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg.get("SMTP_USER") or cfg["ALERT_EMAIL_TO"]
    msg["To"] = cfg["ALERT_EMAIL_TO"]
    msg.set_content(body)
    port = int(cfg.get("SMTP_PORT") or 587)
    if port == 465:
        server = smtplib.SMTP_SSL(cfg["SMTP_HOST"], port, timeout=timeout)
    else:
        server = smtplib.SMTP(cfg["SMTP_HOST"], port, timeout=timeout)
        server.starttls()
    with server:
        if cfg.get("SMTP_USER"):
            server.login(cfg["SMTP_USER"], cfg.get("SMTP_PASSWORD", ""))
        server.send_message(msg)


def notify(cfg: dict, subject: str, text: str) -> list[str]:
    """Send to every configured channel. Returns a list of error messages (empty = all sent)."""
    errors = []
    channels = channels_configured(cfg)
    if not channels:
        return ["No alert channel is configured (Telegram or e-mail)."]
    if "telegram" in channels:
        try:
            send_telegram(cfg["TELEGRAM_BOT_TOKEN"], cfg["TELEGRAM_CHAT_ID"], f"{subject}\n{text}")
        except Exception as exc:
            errors.append(str(exc))
    if "email" in channels:
        try:
            send_email(cfg, subject, text)
        except Exception as exc:
            errors.append(f"E-mail send failed: {exc}")
    return errors
