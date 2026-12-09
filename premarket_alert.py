#!/usr/bin/env python3
"""Write a Slack pre-market message (Yahoo Finance prices) for send_alert_slack.py to post, with:
  - Reversal Watch stocks whose pre-market price is above their bearish Supertrend line, the
    level where the trend would flip bullish (levels from data/reversal_watch.json);
  - Bullish Re-entry stocks more than SLACK_MIN_GAIN % above yesterday's close
    (list from data/alerts_state.json).
Both files are written by the last generate_supertrend.py run.

Usage: premarket_alert.py SLACK_FILE
  SLACK_FILE is removed and not rewritten when no stock qualifies or there is no pre-market
  data today (weekend or holiday).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

import finviz_news
from generate_supertrend import SITE_URL, SLACK_MIN_GAIN, slack_escape, tradingview_url

DATA = Path("data")
EASTERN = ZoneInfo("America/New_York")


def premarket_changes(symbols: list[str]) -> dict[str, tuple[float, float]]:
    """{symbol: (latest pre-market price, % vs previous close)} for symbols traded pre-market today."""
    bars = yf.download(symbols, period="2d", interval="5m", prepost=True, progress=False, auto_adjust=False)
    if bars.empty:
        return {}
    times = bars.index.tz_convert(EASTERN)
    today = datetime.now(EASTERN).date()
    pre = bars["Close"][(times.date == today) & (times.time < pd.Timestamp("09:30").time())]
    if pre.empty:
        return {}
    daily = yf.download(symbols, period="5d", interval="1d", progress=False, auto_adjust=False)["Close"]
    prev_close = daily[daily.index.date < today].ffill().iloc[-1]
    latest = pre.ffill().iloc[-1]
    out = {}
    for sym in symbols:
        price, prev = latest.get(sym), prev_close.get(sym)
        if pd.notna(price) and pd.notna(prev) and prev:
            out[sym] = (float(price), float((price / prev - 1) * 100))
    return out


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    path = Path(sys.argv[1])
    path.unlink(missing_ok=True)

    watch = read_json(DATA / "reversal_watch.json")
    levels = {sym: v["supertrend"] for sym, v in watch.get("stocks", {}).items()}
    reentry = read_json(DATA / "alerts_state.json").get("lists", {}).get("flipped", [])
    if not levels and not reentry:
        print("Pre-market: Reversal Watch and Bullish Re-entry are both empty.")
        return 0

    changes = premarket_changes(sorted(set(levels) | set(reentry)))
    # (symbol, price, % vs yesterday's close, % above the Supertrend line)
    crossed = sorted(
        ((sym, *changes[sym], (changes[sym][0] / levels[sym] - 1) * 100)
         for sym in levels if sym in changes and changes[sym][0] > levels[sym]),
        key=lambda m: -m[3],
    )
    # (symbol, price, % vs yesterday's close)
    movers = sorted(
        ((sym, *changes[sym]) for sym in reentry if sym in changes and changes[sym][1] > SLACK_MIN_GAIN),
        key=lambda m: -m[2],
    )
    summary = (f"{len(crossed)} of {len(levels)} Reversal Watch above the Supertrend, "
               f"{len(movers)} of {len(reentry)} Bullish Re-entry up more than {SLACK_MIN_GAIN:g}% "
               f"({len(changes)} with pre-market data)")
    if not crossed and not movers:
        print(f"Pre-market: nothing to post: {summary}.")
        return 0

    companies = read_json(DATA / "companies.json")
    now = datetime.now(EASTERN)

    def stock_line(sym: str, price: float, pct: float, extra: str = "") -> list[str]:
        name = slack_escape(companies.get(sym, ""))
        return [f"• <{tradingview_url(sym)}|{slack_escape(sym)}> {name} — {price:,.2f} ({pct:+.2f}%){extra}",
                *finviz_news.slack_lines(sym, companies.get(sym, ""), slack_escape)]

    lines = [
        f"*Pre-market {now:%Y-%m-%d}*",
        f"_Latest pre-market price at {now:%-I:%M %p %Z}; % change vs yesterday's close_",
    ]
    if crossed:
        lines += ["", f"*Reversal Watch: above the Supertrend* ({len(crossed)})",
                  f"_Pre-market price vs the bearish Supertrend line from {watch.get('as_of', '?')} (Heikin Ashi)_"]
        for sym, price, pct, above in crossed:
            lines += stock_line(sym, price, pct, f" · Supertrend {levels[sym]:,.2f} ({above:+.2f}% above)")
    if movers:
        lines += ["", f"*Bullish Re-entry: up more than {SLACK_MIN_GAIN:g}%* ({len(movers)})"]
        for sym, price, pct in movers:
            lines += stock_line(sym, price, pct)
    lines += ["", f"<{SITE_URL}|Open the dashboard>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Pre-market: {summary}: {', '.join(m[0] for m in crossed + movers)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
