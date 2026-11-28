"""
Scheduled fundamental-health + DCA digest for long-term holdings.

Run:  python health_alert.py            # print report, email if SMTP configured
      python health_alert.py --dry-run  # print only
      python health_alert.py --only-alerts  # email only when 🔴/🟡 or DCA candidates

Env:  SMTP_USER, SMTP_PASS (Gmail App Password), ALERT_TO (default: SMTP_USER)
"""
from __future__ import annotations

import argparse
import html
import os
import smtplib
import sys
from datetime import datetime
from email.mime.text import MIMEText

import health
from portfolio import HOLDINGS


def collect():
    import yfinance as yf
    rows = []
    for t in HOLDINGS:
        try:
            rep = health.run_health_check(t)
        except Exception as e:
            print(f"[warn] {t}: health check failed: {e}", file=sys.stderr)
            rep = health.HealthReport(t)
        try:
            close = yf.Ticker(t).history(period="1y", interval="1d")["Close"]
        except Exception:
            close = None
        px = health.price_signal(close)
        sig, why = health.dca_signal(rep, px)
        rows.append((rep, px, sig, why))
    order = {"red": 0, "warn": 1, "na": 2, "ok": 3}
    rows.sort(key=lambda r: (order[r[0].overall], health.DCA_RANK[r[2]]))
    return rows


def to_text(rows) -> str:
    out = [f"Fundamental Health & DCA — {datetime.now():%Y-%m-%d}", ""]
    for rep, px, sig, why in rows:
        dd = f"{px.drawdown:+.1f}%" if px.drawdown is not None else "–"
        out.append(f"{rep.ticker:6} {rep.label:45} | {rep.stage_label:20} | {sig:18} | dari high {dd} | {why}")
        for c in rep.issues:
            out.append(f"         {c.icon} {c.name}: {c.value} — {c.detail}")
    return "\n".join(out)


def to_html(rows) -> str:
    def cell(x):
        return f"<td style='padding:6px 10px;border:1px solid #e2e8f0'>{html.escape(str(x))}</td>"
    trs = []
    for rep, px, sig, why in rows:
        issues = "<br>".join(html.escape(f"{c.icon} {c.name}: {c.value} — {c.detail}") for c in rep.issues) or "–"
        dd = f"{px.drawdown:+.1f}%" if px.drawdown is not None else "–"
        trs.append("<tr>" + cell(rep.ticker) + cell(rep.label) + cell(rep.stage_label) + cell(sig) + cell(dd) + cell(why)
                   + f"<td style='padding:6px 10px;border:1px solid #e2e8f0;font-size:12px'>{issues}</td></tr>")
    head = "".join(f"<th style='padding:6px 10px;background:#f1f5f9;border:1px solid #e2e8f0'>{h}</th>"
                   for h in ["Ticker", "Fundamental", "Fase", "Sinyal DCA", "Dari High 52w", "Alasan", "Isu"])
    return (f"<h2>🩺 Fundamental Health & 🛒 DCA — {datetime.now():%Y-%m-%d}</h2>"
            f"<table style='border-collapse:collapse;font-family:sans-serif;font-size:13px'>"
            f"<tr>{head}</tr>{''.join(trs)}</table>"
            "<p style='color:#64748b;font-size:12px'>🔴 = fundamental rusak (hentikan DCA, cek tesis) · "
            "🟡 = waspada · 🟢 = sehat. Educational only, not financial advice.</p>")


def send(subject: str, body_html: str) -> None:
    user, pw = os.environ.get("SMTP_USER"), os.environ.get("SMTP_PASS")
    to = os.environ.get("ALERT_TO") or user
    if not user or not pw:
        print("[info] SMTP_USER/SMTP_PASS not set — email skipped.")
        return
    msg = MIMEText(body_html, "html", "utf-8")
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    with smtplib.SMTP("smtp.gmail.com", 587) as srv:
        srv.starttls()
        srv.login(user, pw)
        srv.send_message(msg)
    print(f"[info] email sent to {to}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-alerts", action="store_true")
    a = ap.parse_args()

    rows = collect()
    print(to_text(rows))
    n_red = sum(r[0].overall == "red" for r in rows)
    n_warn = sum(r[0].overall == "warn" for r in rows)
    dca = [r[0].ticker for r in rows if health.DCA_RANK[r[2]] <= 1]

    if a.dry_run or (a.only_alerts and not (n_red or n_warn or dca)):
        return 0
    parts = []
    if n_red:
        parts.append(f"🔴 {n_red} rusak")
    if n_warn:
        parts.append(f"🟡 {n_warn} waspada")
    if dca:
        parts.append("🛒 DCA: " + ",".join(dca))
    subject = "[Portfolio Health] " + (" | ".join(parts) or "🟢 semua sehat")
    send(subject, to_html(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
