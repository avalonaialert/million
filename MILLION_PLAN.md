# Million — Supertrend Monitor: planned changes

Site: https://avalonaialert.github.io/million/
Sections today: Bullish Re-entry, Above VWAP · Rising, Multi-Timeframe Rising, SMA Gaining, RSI 70, Combined, Above VWAP Band.

## 1. Global filter (all sections, including the new re-entry section)
- Timeframe: daily bars.
- ADX rising: today's ADX > yesterday's ADX (no minimum level).
- PSAR bullish: standard settings 0.02 / 0.02 / 0.2, close above the SAR.
- Stocks that fail are hidden (hard filter, not a toggle). Summary-card counts reflect the filtered lists.
- Exception: Pullback Watch (below) is not PSAR-filtered, because those stocks are in a bearish phase.

## 2. Bullish Re-entry (rework the existing section if it fits; otherwise add a new one)
A stock qualifies when all of these hold:
1. It was in "Above VWAP · Rising" at some point in the last 5 months.
2. After that, the daily Supertrend flipped bearish.
3. Then the Supertrend flipped back to bullish.
4. Today the Supertrend line is rising and ADX is rising (both above yesterday), and PSAR is bullish.
Example: CRWD flipped bearish around Aug 27 2026, then back to bullish in September, with Supertrend and ADX rising into October.

## 3. Pullback Watch (new, filled in automatically)
- Stocks that were in "Above VWAP · Rising" within the last 5 months and have since flipped bearish, but have not yet met the re-entry rules.
- Move to Bullish Re-entry when they qualify; drop off after more than 5 months out of Above VWAP · Rising.

## 4. Hourly alerts
- Schedule: market days only (skip holidays), hourly at about 9:45, 10:45, 11:45, 12:45, 1:45, 2:45 and 3:45 ET.
- Each run: run the local Python script that pulls the latest Yahoo data, apply the filters, then rank.
- Ranking: steepest ADX rise first (e.g. today's ADX minus the ADX 3 days ago), with well-known names (S&P 100 or large cap) moved up.
- Delivery: Slack (connected workspace or webhook). Still to decide: the channel or a DM, and top 5 or top 10 per alert.
- Runs on the laptop, so the Mac must be awake and the Claude desktop app open.

## 5. ADX peak flag (regular sections only, not Bullish Re-entry or Pullback Watch)
- Daily ADX only, no intraday tracking.
- Record each stock's ADX peaks. A peak = ADX tops out and then falls 3 days in a row.
- Compare today's live daily ADX with the stock's most recent previous peak:
  - 🟢 New peak: above the most recent peak.
  - ⚠️ Below prior peak: rising but not yet past it (a warning).
- Example alert line: `MSI · ADX 31.4 (+2.8 in 3d) · 🟢 new peak (prev 29.0)`

## Open questions
- What the existing Bullish Re-entry section does today.
- The command that runs the Yahoo script, and what it outputs.
- The Slack channel (or DM) and how many stocks per alert.