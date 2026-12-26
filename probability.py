"""5-Day Probability: chance that the close 5 trading days from now is at least 3% above today's
close (and at least 3% below it), for every stock, from a logistic model on ~70 factors.

The model is refit once a day on the three years of labelled days before the most recent year,
and its probabilities are calibrated (isotonic) on that most recent year, which it never saw, so a
stock shown at 40% has risen 3% or more about 40% of the time in that year.

Also keeps a live record of each day's top 10 (data/prob_picks.json) and shows how they did
5 trading days later, next to the walk-forward backtest (data/prob_backtest.json).

    python probability.py --backtest   # recompute data/prob_backtest.json (a few minutes)
"""
from __future__ import annotations

import html
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HOLD = 5  # trading days held
UP, DOWN = 0.03, -0.03  # target moves over the hold
TOPK = 10  # picks recorded each day and highlighted in the tab
SHOW = 50  # rows shown in the tab
FIT_YEARS, CAL_YEARS = 3, 1
LAMBDA = 20.0  # L2 penalty (same as scikit-learn C=0.05)
LOAD_FROM = "2021-06-01"  # enough warm-up (200-day SMA, 52-week high, monthly bars) before training
MODEL_FILE = Path(".local/prob_model.pkl")
PICKS_NAME, BACKTEST_NAME = "prob_picks.json", "prob_backtest.json"  # in the data directory

LABELS = {
    "ret1": "Day change", "roc5": "5-day ROC", "roc10": "10-day ROC", "roc20": "20-day ROC", "gap": "Gap at open",
    "body": "Open-to-close move", "close_pos": "Close position in day's range", "range_pct": "Day's range",
    "atr_pct": "ATR %", "vol20": "20-day volatility", "up_days10": "Up days in last 10",
    "big_up_rate60": "+1% days in last 60", "dist_high52": "Distance from 52-week high",
    "sma3_gap": "Close vs SMA 3", "sma9_gap": "Close vs SMA 9", "sma20_gap": "Close vs SMA 20",
    "sma50_gap": "Close vs SMA 50", "sma200_gap": "Close vs SMA 200", "sma3_slope": "SMA 3 slope",
    "sma9_slope": "SMA 9 slope", "sma20_slope": "SMA 20 slope", "sma50_slope": "SMA 50 slope",
    "sma_stack": "SMA stack 3>9>20>50>200", "ema9_21": "EMA 9 vs EMA 21", "ema9_slope": "EMA 9 slope",
    "ema21_slope": "EMA 21 slope", "rsi": "RSI", "rsi_minus_sma": "RSI vs its SMA", "rsi_chg": "RSI change",
    "st_dir": "Supertrend direction", "st_slope": "Supertrend slope", "st_gap": "Close vs Supertrend",
    "st_age": "Supertrend trend age", "vwap_gap": "Close vs yearly VWAP", "vwap_band_gap": "Supertrend vs VWAP band",
    "sma3_upper_gap": "SMA 3 vs VWAP upper band", "sma3_above_upper": "SMA 3 above VWAP band",
    "sma3_flip_up": "SMA 3 turned up today", "sma9_flip_up": "SMA 9 turned up today",
    "sma20_flip_up": "SMA 20 turned up today", "sma3_up_days": "Days SMA 3 rising",
    "sma9_up_days": "Days SMA 9 rising", "sma20_up_days": "Days SMA 20 rising", "adx": "ADX", "adx_chg": "ADX change",
    "psar_gap": "Close vs PSAR", "wk_roc1": "Week so far", "wk_sma3_up": "Weekly SMA 3 rising",
    "wk_sma3_gap": "Close vs weekly SMA 3", "mo_roc1": "Month so far", "mo_sma3_up": "Monthly SMA 3 rising",
    "mo_sma3_gap": "Close vs monthly SMA 3", "wk_rsi_prev": "Weekly RSI (last week)",
    "mo_rsi_prev": "Monthly RSI (last month)", "wk_st_dir": "Weekly Supertrend direction",
    "wk_st_up": "Weekly Supertrend rising", "mo_st_dir": "Monthly Supertrend direction",
    "mo_st_up": "Monthly Supertrend rising", "dow": "Day of week", "mkt_ret1": "Market day change",
    "mkt_roc5": "Market 5-day change", "mkt_breadth20": "Market breadth (above SMA 20)",
    "mkt_vol20": "Market volatility", "rel_ret1": "Day change vs market", "rel_roc5": "5-day change vs market",
    "rank_ret1": "Day change rank", "rank_roc5": "5-day ROC rank", "rank_roc20": "20-day ROC rank",
    "rank_atr_pct": "ATR % rank", "rank_rsi": "RSI rank",
}
FEATURES = list(LABELS)  # volume factors are left out: at 3:45 PM today's volume is still partial


# ---------------------------------------------------------------- factors
def _sma(x: pd.Series, n: int) -> pd.Series:
    return x.rolling(n).mean()


def _period_close_features(close: pd.Series, period: pd.Series, prefix: str) -> pd.DataFrame:
    """Weekly/monthly factors with the current period in progress (today's close = its close so far)."""
    last = close.groupby(period).last()
    pos = period.map({p: i for i, p in enumerate(last.index)}).to_numpy()
    vals = last.to_numpy()
    prev = lambda k: np.where(pos - k >= 0, vals[np.clip(pos - k, 0, None)], np.nan)
    c, p1, p2, p3 = close.to_numpy(), prev(1), prev(2), prev(3)
    return pd.DataFrame({
        f"{prefix}_roc1": c / p1 - 1,
        f"{prefix}_sma3_up": (c > p3).astype(float),  # SMA 3 rising <=> close above the close 3 periods back
        f"{prefix}_sma3_gap": c / ((c + p1 + p2) / 3) - 1,
    }, index=close.index)


def _period_rsi(close: pd.Series, period: pd.Series, rsi) -> np.ndarray:
    last = close.groupby(period).last()
    return period.map(pd.Series(rsi(last.to_numpy()), index=last.index).shift(1)).to_numpy()


def _period_supertrend(df, rule, period_ids, heikin_ashi, supertrend):
    """Direction and rising flag of the Heikin Ashi Supertrend on the last completed period."""
    bars = (df.set_index("dt")[["Open", "High", "Low", "Close"]]
            .resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna())
    if len(bars) < 15:
        return np.full(len(df), np.nan), np.full(len(df), np.nan)
    line, direction = supertrend(heikin_ashi(bars), 10, 3.0)
    up = np.r_[np.nan, ((direction[1:] == 1) & (direction[:-1] == 1) & (line[1:] > line[:-1])).astype(float)]
    key = bars.index.strftime("%Y-%m-%d" if rule.startswith("W") else "%Y-%m")
    d = pd.Series(direction.astype(float), index=key).shift(1)
    u = pd.Series(up, index=key).shift(1)
    return period_ids.map(d).to_numpy(), period_ids.map(u).to_numpy()


def stock_factors(path: Path, load_from: str = LOAD_FROM) -> pd.DataFrame | None:
    """One row per trading day for one stock: factors known at that day's close, plus the 5-day return."""
    from generate_supertrend import adx, heikin_ashi, psar, rsi, supertrend, yearly_vwap

    df = pd.read_csv(path)
    df["Date"] = df["Date"].astype(str).str[:10]
    df = df[(df["Date"] >= load_from) & (df["Volume"] > 0)].reset_index(drop=True)
    if len(df) < 300:
        return None
    df["dt"] = pd.to_datetime(df["Date"])
    c, h, l, o, v = (df[k].astype(float) for k in ("Close", "High", "Low", "Open", "Volume"))
    f = pd.DataFrame({"date": df["Date"], "sym": path.stem, "close": c})
    f["ret1"] = c.pct_change()
    for n in (5, 10, 20):
        f[f"roc{n}"] = c.pct_change(n)
    f["gap"] = o / c.shift(1) - 1
    f["body"] = c / o - 1
    f["close_pos"] = (c - l) / (h - l).replace(0, np.nan)
    f["range_pct"] = (h - l) / c
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    f["vol20"] = f["ret1"].rolling(20).std()
    f["up_days10"] = (f["ret1"] > 0).rolling(10).mean()
    f["big_up_rate60"] = (f["ret1"] >= 0.01).rolling(60).mean()
    f["dist_high52"] = c / c.rolling(252).max() - 1
    for n in (3, 9, 20, 50, 200):
        m = _sma(c, n)
        f[f"sma{n}_gap"] = c / m - 1
        if n <= 50:
            f[f"sma{n}_slope"] = m.pct_change()
    f["sma_stack"] = sum((_sma(c, a) > _sma(c, b)).astype(int) for a, b in ((3, 9), (9, 20), (20, 50), (50, 200)))
    e9, e21 = c.ewm(span=9, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    f["ema9_21"], f["ema9_slope"], f["ema21_slope"] = e9 / e21 - 1, e9.pct_change(), e21.pct_change()
    r = pd.Series(rsi(c.to_numpy()))
    f["rsi"], f["rsi_minus_sma"], f["rsi_chg"] = r, r - r.rolling(14).mean(), r.diff()

    ha = heikin_ashi(df)
    line, direction = supertrend(ha, 10, 3.0)
    f["st_dir"] = direction
    f["st_slope"] = np.where((direction == 1) & (np.r_[0, direction[:-1]] == 1),
                             np.r_[np.nan, line[1:] / line[:-1] - 1], 0.0)
    f["st_gap"] = c / line - 1
    dser = pd.Series(direction)
    f["st_age"] = dser.groupby(dser.ne(dser.shift()).cumsum()).cumcount() + 1
    vwap, upper = yearly_vwap(ha, v.to_numpy(), df["Date"].str[:4].to_numpy(), 1.0)
    f["vwap_gap"] = c / vwap - 1
    f["vwap_band_gap"] = line / upper - 1
    s3 = _sma(c, 3).to_numpy()
    f["sma3_upper_gap"] = s3 / upper - 1
    f["sma3_above_upper"] = (s3 > upper).astype(float)
    for n in (3, 9, 20):
        sl = _sma(c, n).diff()
        f[f"sma{n}_flip_up"] = ((sl > 0) & (sl.shift(1) <= 0)).astype(float)
        up = (sl > 0).astype(int)
        f[f"sma{n}_up_days"] = up.groupby((up != up.shift()).cumsum()).cumsum()
    a = adx(ha["high"].to_numpy(), ha["low"].to_numpy(), ha["close"].to_numpy())
    f["adx"], f["adx_chg"] = a, np.r_[np.nan, np.diff(a)]
    f["psar_gap"] = ha["close"].to_numpy() / psar(ha["high"].to_numpy(), ha["low"].to_numpy(), ha["close"].to_numpy()) - 1

    week = (df["dt"] + pd.to_timedelta((4 - df["dt"].dt.dayofweek) % 7, unit="D")).dt.strftime("%Y-%m-%d")
    month = df["Date"].str[:7]
    f = pd.concat([f, _period_close_features(c, week, "wk"), _period_close_features(c, month, "mo")], axis=1)
    f["wk_rsi_prev"], f["mo_rsi_prev"] = _period_rsi(c, week, rsi), _period_rsi(c, month, rsi)
    f["wk_st_dir"], f["wk_st_up"] = _period_supertrend(df, "W-FRI", week, heikin_ashi, supertrend)
    f["mo_st_dir"], f["mo_st_up"] = _period_supertrend(df, "ME", month, heikin_ashi, supertrend)
    f["dow"] = df["dt"].dt.dayofweek
    f["r5"] = c.shift(-HOLD) / c - 1
    return f


def build_factors(data_dir: Path, load_from: str = LOAD_FROM) -> pd.DataFrame:
    frames = [x for p in sorted(data_dir.glob("*.csv")) if (x := stock_factors(p, load_from)) is not None]
    f = pd.concat(frames, ignore_index=True)
    g = f.groupby("date")
    f["mkt_ret1"] = g["ret1"].transform("mean")
    f["mkt_roc5"] = g["roc5"].transform("mean")
    f["mkt_breadth20"] = g["sma20_gap"].transform(lambda s: (s > 0).mean())
    f["mkt_vol20"] = g["vol20"].transform("median")
    f["rel_ret1"] = f["ret1"] - f["mkt_ret1"]
    f["rel_roc5"] = f["roc5"] - f["mkt_roc5"]
    for col in ("ret1", "roc5", "roc20", "atr_pct", "rsi"):
        f[f"rank_{col}"] = g[col].rank(pct=True)
    # A date only some stocks have (e.g. a partial download) would skew the market factors.
    counts = f.groupby("date")["sym"].transform("size")
    return f[counts >= 0.8 * f["sym"].nunique()].reset_index(drop=True)


# ---------------------------------------------------------------- model (numpy only)
class Prep:
    """Clip each factor to its 1st-99th percentile, fill gaps with the median, standardize."""

    def __init__(self, x: pd.DataFrame):
        self.lo, self.hi = x.quantile(0.01).to_numpy(), x.quantile(0.99).to_numpy()
        self.med = x.median().to_numpy()
        z = self._clip(x)
        self.mean, self.std = z.mean(0), z.std(0)
        self.std[self.std == 0] = 1.0

    def _clip(self, x: pd.DataFrame) -> np.ndarray:
        a = np.clip(x.to_numpy(dtype=float), self.lo, self.hi)
        return np.where(np.isnan(a), self.med, a)

    def __call__(self, x: pd.DataFrame) -> np.ndarray:
        return (self._clip(x) - self.mean) / self.std


def fit_logistic(z: np.ndarray, y: np.ndarray, lam: float = LAMBDA) -> np.ndarray:
    """L2-penalized logistic regression by Newton's method; returns [intercept, weights...]."""
    x = np.hstack([np.ones((len(z), 1)), z])
    w = np.zeros(x.shape[1])
    pen = np.full(x.shape[1], lam)
    pen[0] = 0.0
    for _ in range(30):
        p = 1 / (1 + np.exp(-(x @ w)))
        grad = x.T @ (p - y) + pen * w
        hess = (x * (p * (1 - p))[:, None]).T @ x + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict_logistic(w: np.ndarray, z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-(w[0] + z @ w[1:])))


def fit_isotonic(score: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pool-adjacent-violators; returns (upper score of each block, block hit rate)."""
    order = np.argsort(score)
    s, t = score[order], y[order].astype(float)
    vals, wts, tops = [], [], []
    for si, ti in zip(s, t):
        vals.append(ti); wts.append(1.0); tops.append(si)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            v2, w2, t2 = vals.pop(), wts.pop(), tops.pop()
            v1, w1 = vals.pop(), wts.pop()
            tops.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); tops.append(t2)
    return np.array(tops), np.array(vals)


def apply_isotonic(cal: tuple[np.ndarray, np.ndarray], score: np.ndarray) -> np.ndarray:
    tops, vals = cal
    return vals[np.clip(np.searchsorted(tops, score), 0, len(vals) - 1)]


def fit_bundle(f: pd.DataFrame, last_labelled: str) -> dict:
    """Fit on FIT_YEARS of labelled days before the last CAL_YEARS, calibrate on those CAL_YEARS."""
    cal_from = (pd.Timestamp(last_labelled) - pd.DateOffset(years=CAL_YEARS)).strftime("%Y-%m-%d")
    fit_from = (pd.Timestamp(cal_from) - pd.DateOffset(years=FIT_YEARS)).strftime("%Y-%m-%d")
    lab = f[f["r5"].notna() & (f["date"] <= last_labelled)]
    fit = lab[(lab["date"] >= fit_from) & (lab["date"] < cal_from)]
    cal = lab[lab["date"] >= cal_from]
    # The last HOLD days before cal_from have labels that overlap the calibration year; drop them.
    fit_days = sorted(fit["date"].unique())
    fit = fit[fit["date"] < fit_days[-HOLD]] if len(fit_days) > HOLD else fit
    prep = Prep(fit[FEATURES])
    zf, zc = prep(fit[FEATURES]), prep(cal[FEATURES])
    out = {"prep": prep, "fit_from": fit_from, "cal_from": cal_from, "last_labelled": last_labelled,
           "n_fit": len(fit), "n_cal": len(cal)}
    for name, y_fit, y_cal in (("up", fit["r5"] >= UP, cal["r5"] >= UP), ("down", fit["r5"] <= DOWN, cal["r5"] <= DOWN)):
        w = fit_logistic(zf, y_fit.to_numpy(float))
        out[name] = w
        out[f"{name}_cal"] = fit_isotonic(predict_logistic(w, zc), y_cal.to_numpy(float))
        out[f"{name}_base"] = float(y_cal.mean())
    return out


def score(bundle: dict, rows: pd.DataFrame) -> pd.DataFrame:
    z = bundle["prep"](rows[FEATURES])
    out = rows[["date", "sym", "close", "ret1"]].copy()
    for name in ("up", "down"):
        raw = predict_logistic(bundle[name], z)
        out[f"p_{name}"] = apply_isotonic(bundle[f"{name}_cal"], raw)
        out[f"raw_{name}"] = raw  # breaks ties between stocks in the same calibrated step
    # Factors pushing P(up) higher the most for this stock (weight x standardized value)
    contrib = z * bundle["up"][1:]
    top = np.argsort(-contrib, axis=1)[:, :3]
    out["factors"] = [[FEATURES[j] for j in idx if contrib[i, j] > 0] for i, idx in enumerate(top)]
    return out


# ---------------------------------------------------------------- daily run
def last_labelled_day(days: list[str]) -> str:
    return days[-HOLD - 1]  # its 5-day return ends on the latest day


def run(data_dir: Path) -> dict | None:
    """Score today's stocks; refit the model when the training window has moved. None on failure."""
    try:
        f = build_factors(data_dir)
    except Exception as exc:  # never break the page over this tab
        print(f"5-Day Probability: factors failed: {exc}")
        return None
    days = sorted(f["date"].unique())
    as_of, last_lab = days[-1], last_labelled_day(days)
    bundle = None
    if MODEL_FILE.exists():
        try:
            bundle = pickle.loads(MODEL_FILE.read_bytes())
            if bundle.get("last_labelled") != last_lab or bundle.get("features") != FEATURES:
                bundle = None
        except Exception:
            bundle = None
    if bundle is None:
        bundle = fit_bundle(f, last_lab)
        bundle["features"] = FEATURES
        MODEL_FILE.parent.mkdir(exist_ok=True)
        MODEL_FILE.write_bytes(pickle.dumps(bundle))
        print(f"5-Day Probability: refit on {bundle['fit_from']}..{bundle['cal_from']}, calibrated to {last_lab}")
    today = score(bundle, f[f["date"] == as_of]).sort_values(["p_up", "raw_up"], ascending=False).reset_index(drop=True)
    picks = record_picks(today, as_of, data_dir / PICKS_NAME)
    bt = data_dir / BACKTEST_NAME
    return {"as_of": as_of, "today": today, "bundle": bundle, "live": live_record(picks, f),
            "backtest": json.loads(bt.read_text()) if bt.exists() else None}


def record_picks(today: pd.DataFrame, as_of: str, path: Path) -> dict:
    """Keep today's top 10 (rewritten on each run until the day ends)."""
    picks = json.loads(path.read_text()) if path.exists() else {}
    picks[as_of] = [[r.sym, round(float(r.p_up), 4), round(float(r.p_down), 4), round(float(r.close), 4)]
                    for r in today.head(TOPK).itertuples()]
    picks = dict(sorted(picks.items())[-400:])
    path.write_text(json.dumps(picks, separators=(",", ":")) + "\n", encoding="utf-8")
    return picks


def live_record(picks: dict, f: pd.DataFrame) -> dict:
    """How each recorded day's top 10 did 5 trading days later, vs all stocks, from the pick price."""
    days = sorted(f["date"].unique())
    pos = {d: i for i, d in enumerate(days)}
    close = f.pivot_table(index="date", columns="sym", values="close")
    out = []
    for day, rows in picks.items():
        if day not in pos or pos[day] + HOLD >= len(days):
            continue
        exit_day = days[pos[day] + HOLD]
        rets = [close.at[exit_day, s] / c - 1 for s, _, _, c in rows if s in close.columns and close.at[exit_day, s] == close.at[exit_day, s]]
        all_ret = (close.loc[exit_day] / close.loc[day] - 1).mean()
        if rets:
            out.append({"day": day, "exit": exit_day, "ret": float(np.mean(rets)), "all": float(all_ret),
                        "up3": float(np.mean([r >= UP for r in rets])), "down3": float(np.mean([r <= DOWN for r in rets])),
                        "promised": float(np.mean([p for _, p, _, _ in rows]))})
    return {"days": out}


# ---------------------------------------------------------------- page
def _pct(v: float, digits: int = 0) -> str:
    return f"{v * 100:.{digits}f}%"


def _signed(v: float) -> str:
    return f"{v * 100:+.2f}%"


def panel(result: dict | None, companies: dict[str, str], stock_cell, change_cell, row) -> tuple[str, str]:
    """(tab count, panel HTML)."""
    if result is None:
        body = '<p class="filter-note" style="margin:12px 16px">The probability model could not run this time (see the run log).</p>'
        return "0", _wrap(body, "", 0)
    today, b = result["today"], result["bundle"]
    rows = []
    for i, r in enumerate(today.head(SHOW).itertuples(), 1):
        factors = ", ".join(html.escape(LABELS.get(k, k)) for k in r.factors) or '<span class="dim">&mdash;</span>'
        edge = r.p_up - r.p_down
        tone = "up" if edge > 0 else "bear"
        rows.append(row(r.sym, companies, [
            f'<td class="num" data-v="{i}">{"<b>%d</b>" % i if i <= TOPK else i}</td>',
            stock_cell(r.sym, companies),
            f'<td class="num" data-v="{r.close}">{r.close:,.2f}</td>',
            change_cell(r.ret1 * 100),
            f'<td class="num" data-v="{r.p_up}"><span class="tf up">{_pct(r.p_up)}</span></td>',
            f'<td class="num" data-v="{r.p_down}"><span class="tf bear">{_pct(r.p_down)}</span></td>',
            f'<td class="num" data-v="{edge}"><span class="tf {tone}">{edge * 100:+.0f} pts</span></td>',
            f'<td class="factors">{factors}</td>',
        ], attrs=' class="top"' if i <= TOPK else ""))
    note = (
        f'<p class="filter-note" style="margin:10px 16px 4px">Chance that the close {HOLD} trading days from now is at least '
        f'{UP * 100:.0f}% above today&rsquo;s close (and at least {abs(DOWN) * 100:.0f}% below it), from a logistic model on '
        f'{len(FEATURES)} factors (SMAs, EMAs, ROC, RSI and its SMA, Supertrend, VWAP band, ADX, PSAR, weekly and monthly '
        f'trends, market direction). Fitted on {html.escape(b["fit_from"])} to {html.escape(b["cal_from"])} and calibrated on the '
        f'year after it, to {html.escape(b["last_labelled"])}: in that year {_pct(b["up_base"])} of all stocks rose '
        f'{UP * 100:.0f}%+ and {_pct(b["down_base"])} fell {abs(DOWN) * 100:.0f}%+. Top {SHOW} by chance of rising; '
        f'the top {TOPK} are recorded each day. Not financial advice.</p>'
    )
    return str(min(SHOW, len(today))), _wrap(note, "\n".join(rows), len(rows), _record_html(result))


def _record_html(result: dict) -> str:
    parts = []
    bt = result.get("backtest")
    if bt:
        trs = "".join(
            f'<tr><td>{html.escape(w["from"])} &ndash; {html.escape(w["to"])}{" (test)" if w.get("test") else ""}</td>'
            f'<td class="num">{_signed(w["top_ret"])}</td><td class="num">{_signed(w["all_ret"])}</td>'
            f'<td class="num">{_pct(w["top_up3"])}</td><td class="num">{_pct(w["top_down3"])}</td>'
            f'<td class="num">{_pct(w["promised"])}</td></tr>'
            for w in bt["windows"]
        )
        parts.append(
            f'<details class="prob-record" open><summary>Backtest: top {TOPK} each day, held {HOLD} days '
            f'(each window scored by a model fitted only on earlier data; computed {html.escape(bt["computed"])})</summary>'
            '<table class="mini"><thead><tr><th>Window</th><th class="num">Top 10 avg</th><th class="num">All stocks</th>'
            f'<th class="num">Rose {UP * 100:.0f}%+</th><th class="num">Fell {abs(DOWN) * 100:.0f}%+</th>'
            f'<th class="num">Model said</th></tr></thead><tbody>{trs}</tbody></table></details>'
        )
    live = result["live"]["days"]
    if live:
        n = len(live)
        ret, allr = np.mean([d["ret"] for d in live]), np.mean([d["all"] for d in live])
        beat = sum(d["ret"] > d["all"] for d in live)
        up3, dn3 = np.mean([d["up3"] for d in live]), np.mean([d["down3"] for d in live])
        parts.append(
            f'<p class="filter-note" style="margin:4px 16px 8px"><b>Live record</b> ({n} pick day{"s" if n != 1 else ""} '
            f'completed, {html.escape(live[0]["day"])} to {html.escape(live[-1]["day"])}): top {TOPK} averaged {_signed(ret)} over '
            f'{HOLD} days vs {_signed(allr)} for all stocks, ahead on {beat} of {n} days; {_pct(up3)} rose '
            f'{UP * 100:.0f}%+, {_pct(dn3)} fell {abs(DOWN) * 100:.0f}%+.</p>'
        )
    else:
        parts.append(f'<p class="filter-note" style="margin:4px 16px 8px"><b>Live record</b>: starts {HOLD} trading days '
                     'after the first recorded picks.</p>')
    return "".join(parts)


def _wrap(note: str, rows: str, n: int, record: str = "") -> str:
    return f"""      <section class="card panel" role="tabpanel" id="panel-prob" aria-labelledby="tab-prob" hidden>
        <div class="panel-head">
          <h2>5-Day Probability</h2>
          <input type="search" class="search" placeholder="Search" aria-label="Search symbol or company">
        </div>
{note}
        <div class="table-wrap">
          <table data-sort="0" data-dir="ascending">
            <thead><tr>
              <th class="num" data-type="num">#</th>
              <th data-type="text">Stock</th>
              <th class="num" data-type="num">Close</th>
              <th class="num" data-type="num">Day</th>
              <th class="num" data-type="num" title="Chance the close {HOLD} trading days from now is {UP * 100:.0f}% or more above today's close">Up {UP * 100:.0f}%+</th>
              <th class="num" data-type="num" title="Chance the close {HOLD} trading days from now is {abs(DOWN) * 100:.0f}% or more below today's close">Down {abs(DOWN) * 100:.0f}%+</th>
              <th class="num" data-type="num" title="Chance up minus chance down, in percentage points">Up &minus; down</th>
              <th>Main factors behind the score</th>
            </tr></thead>
            <tbody>
{rows}
            </tbody>
          </table>
          <div class="empty"{" hidden" if n else ""}>No stocks</div>
        </div>
{record}
      </section>
"""


PANEL_CSS = """
.prob-record { margin: 6px 16px 8px; font-size: 12px; }
.prob-record summary { cursor: pointer; color: var(--muted); }
table.mini { border-collapse: collapse; margin-top: 6px; font-size: 12px; }
table.mini th, table.mini td { padding: 3px 10px; border-bottom: 1px solid var(--grid); text-align: left; }
table.mini .num { text-align: right; font-variant-numeric: tabular-nums; }
td.factors { font-size: 12px; color: var(--muted); max-width: 300px; white-space: normal; line-height: 1.35; }
#panel-prob tr.top td:first-child { color: var(--up); }
"""


# ---------------------------------------------------------------- walk-forward backtest
def backtest(data_dir: Path, windows: int = 7, size: int = 30) -> dict:
    """Score each of the last `windows` 30-day windows with a bundle fitted only on earlier data."""
    f = build_factors(data_dir, load_from="2016-06-01")
    lab = f[f["r5"].notna()]
    days = sorted(lab["date"].unique())
    out = []
    for k in reversed(range(windows)):
        a, b = days[-size * (k + 1)], days[-size * k - 1]
        last_lab = days[days.index(a) - HOLD - 1]  # labels known on the window's first day
        bundle = fit_bundle(f, last_lab)
        te = lab[(lab["date"] >= a) & (lab["date"] <= b)]
        s = score(bundle, te).assign(r5=te["r5"].to_numpy())
        top = s.sort_values(["p_up", "raw_up"], ascending=False).groupby("date").head(TOPK)
        out.append({"from": a, "to": b, "test": k == 0, "top_ret": float(top["r5"].mean()), "all_ret": float(te["r5"].mean()),
                    "top_up3": float((top["r5"] >= UP).mean()), "top_down3": float((top["r5"] <= DOWN).mean()),
                    "promised": float(top["p_up"].mean()), "beat_days": int((top.groupby("date")["r5"].mean()
                                                                            > te.groupby("date")["r5"].mean()).sum()),
                    "n_days": int(te["date"].nunique())})
        print(out[-1], flush=True)
    return {"computed": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"), "windows": out}


if __name__ == "__main__":
    if "--backtest" in sys.argv:
        data = Path(sys.argv[sys.argv.index("--data-dir") + 1]) if "--data-dir" in sys.argv else Path("data")
        result = backtest(data)
        out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else data / BACKTEST_NAME
        out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print("wrote", out)
