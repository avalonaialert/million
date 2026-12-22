"""Latest news headlines for a symbol, from its Finviz quote page."""

from __future__ import annotations

import html
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

NEWS_COUNT = 3  # headlines per stock in the Slack alerts
REQUEST_GAP = 1.5  # seconds between Finviz requests (it answers 429 when hit too fast)
_last_request = 0.0

WHEN = re.compile(r"<td[^>]*>\s*([^<]*?)\s*</td>")
LINK = re.compile(r'<a[^>]*class="tab-link-news"[^>]*href="([^"]+)"[^>]*>\s*([^<]+?)\s*</a>')
SOURCE = re.compile(r"<span>\(([^)<]*)\)</span>")

# Tickers that are also ordinary words only count as $T or (T) in a headline.
WORD_TICKERS = {"ALL", "ON", "NOW", "IT", "CAT", "ARE", "KEY", "LOW", "BALL", "HAS", "CAN", "BIG", "FAST", "MAR", "DAY", "WELL"}
# Name endings that don't identify the company.
SUFFIXES = {
    "inc", "incorporated", "corp", "corporation", "co", "company", "companies", "holdings", "holding",
    "group", "plc", "ltd", "limited", "llc", "lp", "nv", "sa", "se", "ag", "the", "trust",
}
# First words too common to identify a company on their own (the next word is added).
GENERIC = {
    "american", "general", "united", "first", "international", "national", "global", "public", "southern",
    "northern", "western", "eastern", "new", "bank", "energy", "financial", "federal", "digital", "health",
    "universal", "consolidated", "royal", "u.s.", "us", "the", "best", "dollar", "pacific", "atlantic",
}


def _phrase(text: str) -> str:
    """Case-insensitive regex for the text as whole words."""
    return r"(?<![\w.])" + re.escape(text) + r"(?![\w])"


def matcher(symbol: str, company: str):
    """Function telling whether a headline is about this stock: it names the ticker, or a
    distinctive part of the company name ("Biogen", "Palo Alto", "American Express")."""
    tickers = {symbol, symbol.replace("-", "."), symbol.replace("-", "/")}
    ticker_re = "|".join(re.escape(t) for t in sorted(tickers))
    if len(symbol) == 1 or symbol in WORD_TICKERS:
        patterns = [re.compile(r"(?:\$(?:" + ticker_re + r")|\((?:" + ticker_re + r")\))(?!\w)")]
    else:
        patterns = [re.compile(r"(?<![\w$])\$?(?:" + ticker_re + r")(?![\w-])")]
    words = re.sub(r"\([^)]*\)", " ", company).replace(",", " ").split()
    while words and words[-1].lower().rstrip(".") in SUFFIXES:
        words.pop()
    if words:
        lead = words[:1] if words[0].lower() not in GENERIC and len(words[0]) >= 3 else words[:2]
        for part in {" ".join(lead), " ".join(words)}:
            patterns.append(re.compile(_phrase(part), re.I))
    return lambda title: any(p.search(title) for p in patterns)


@dataclass
class Headline:
    when: str  # "Today 04:30PM" or "Dec-02-26 09:15AM"
    title: str
    url: str
    source: str


def _fetch(url: str) -> str | None:
    """GET a Finviz page, spacing requests and retrying once after a 429; None on failure."""
    global _last_request
    for attempt in range(2):
        time.sleep(max(0.0, _last_request + REQUEST_GAP - time.monotonic()))
        _last_request = time.monotonic()
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.read().decode("utf-8", "ignore")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt == 0:
                time.sleep(10)
                continue
            print(f"Finviz news unavailable ({url}): {exc}")
        except Exception as exc:
            print(f"Finviz news unavailable ({url}): {exc}")
        return None
    return None


def headlines(symbol: str, company: str = "", count: int = NEWS_COUNT) -> list[Headline]:
    """The symbol's latest headlines that name it (see matcher), newest first; others are
    skipped. [] if Finviz can't be read."""
    about = matcher(symbol, company)
    page = _fetch(f"https://finviz.com/quote.ashx?t={symbol}")
    if page is None:
        return []
    start = page.find('id="news-table"')
    if start < 0:
        return []
    table = page[start:page.find("</table>", start)]
    out = []
    day = ""
    for row in table.split("<tr")[1:]:
        when, link = WHEN.search(row), LINK.search(row)
        if not when or not link:
            continue
        stamp = html.unescape(when.group(1)).split()
        if len(stamp) == 2:  # Finviz dates only the first headline of each day
            day = stamp[0]
        url, title = link.groups()
        title = html.unescape(title)
        if not about(title):
            continue
        if url.startswith("/"):
            url = "https://finviz.com" + url
        source = SOURCE.search(row)
        out.append(Headline(
            f"{day} {stamp[-1]}".strip(), title, url, html.unescape(source.group(1)) if source else ""
        ))
        if len(out) == count:
            break
    return out


def _is_finviz(url: str) -> bool:
    return re.match(r"https?://([\w-]+\.)*finviz\.com(/|$)", url, re.I) is not None


def slack_lines(symbol: str, company: str, escape) -> list[str]:
    """Indented Slack mrkdwn lines, one per headline (escape = the caller's mrkdwn escaper).
    Headlines hosted on finviz.com are shown as plain text, with no link to Finviz."""
    return [
        "      ◦ "
        + (escape(h.title) if _is_finviz(h.url) else f"<{h.url}|{escape(h.title)}>")
        + (f" _({escape(h.source)}, {escape(h.when)})_" if h.source else f" _({escape(h.when)})_")
        for h in headlines(symbol, company)
    ]
