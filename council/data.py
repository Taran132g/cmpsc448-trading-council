"""Price data, decision dates and point-in-time features.

Every feature for decision date t is computed only from rows dated <= t, so the
agents never see the future. Forward returns (the label) are kept separate.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRICES_CSV = ROOT / "data" / "prices.csv"

# Real ticker -> (code name shown to agents, asset class shown to agents)
ASSETS = {
    "SPY": ("Asset A", "US large-cap equity index fund"),
    "QQQ": ("Asset B", "US tech-heavy equity index fund"),
    "IWM": ("Asset C", "US small-cap equity index fund"),
    "TLT": ("Asset D", "long-duration US government bond fund"),
    "GLD": ("Asset E", "gold fund"),
    "BTC-USD": ("Asset F", "bitcoin (crypto, trades 7 days a week)"),
}
MACRO = {"^VIX": "vix", "^TNX": "us10y", "DX-Y.NYB": "dollar"}
EQUITY_PROXY = "SPY"
DOWNLOAD_START = "2018-01-01"

# Test window starts after the agent model's training cutoff (Haiku 4.5, mid 2025).
TEST_START, TEST_END = "2025-08-01", "2026-11-27"
# Pre-cutoff window, only used for the memorization (leakage) probe.
PROBE_START, PROBE_END = "2022-01-07", "2022-06-24"


def download_prices(end: str = "2026-12-01") -> pd.DataFrame:
    import yfinance as yf

    tickers = list(ASSETS) + list(MACRO)
    raw = yf.download(tickers, start=DOWNLOAD_START, end=end, auto_adjust=True, progress=False)
    close = raw["Close"][tickers].sort_index()
    if close.empty:
        raise RuntimeError("yfinance returned no data")
    PRICES_CSV.parent.mkdir(parents=True, exist_ok=True)
    close.to_csv(PRICES_CSV)
    return close


def load_prices() -> pd.DataFrame:
    if not PRICES_CSV.exists():
        return download_prices()
    return pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)


def series(prices: pd.DataFrame, ticker: str) -> pd.Series:
    return prices[ticker].dropna()


def decision_dates(start: str, end: str) -> list[pd.Timestamp]:
    """Fridays in [start, end] that have a following Friday inside the window (for the label)."""
    fridays = pd.date_range(start, end, freq="W-FRI")
    return list(fridays[:-1])


def close_asof(s: pd.Series, t: pd.Timestamp) -> float:
    return float(s.loc[:t].iloc[-1])


def forward_return(prices: pd.DataFrame, ticker: str, t: pd.Timestamp) -> float:
    """Close-to-close return from decision date t to the next Friday."""
    s = series(prices, ticker)
    nxt = t + pd.Timedelta(days=7)
    return close_asof(s, nxt) / close_asof(s, t) - 1.0


def _rsi(s: pd.Series, n: int = 14) -> float:
    d = s.diff().dropna().iloc[-n * 5:]
    up = d.clip(lower=0).ewm(alpha=1 / n).mean().iloc[-1]
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n).mean().iloc[-1]
    return 100.0 if dn == 0 else float(100 - 100 / (1 + up / dn))


def _pct_rank(hist: pd.Series, x: float) -> float:
    return float((hist < x).mean() * 100)


def _ret(s: pd.Series, t: pd.Timestamp, days: int) -> float:
    past = s.loc[: t - pd.Timedelta(days=days)]
    return float(s.iloc[-1] / past.iloc[-1] - 1) if len(past) else float("nan")


def asset_features(prices: pd.DataFrame, ticker: str, t: pd.Timestamp) -> dict:
    s = series(prices, ticker).loc[:t]
    if len(s) < 260:
        raise ValueError(f"not enough history for {ticker} at {t.date()}")
    daily = s.pct_change().dropna()
    per_year = 365 if ticker == "BTC-USD" else 252
    sma = {n: s.iloc[-n:].mean() for n in (20, 50, 200)}
    vol20 = daily.iloc[-20:].std() * np.sqrt(per_year)
    vol_hist = daily.rolling(20).std().iloc[-per_year:] * np.sqrt(per_year)
    weekly = s.resample("W-FRI").last().loc[:t].iloc[-27:]
    wk_rets = s.resample("W-FRI").last().pct_change().dropna().loc[:t].iloc[-52:]
    hi52 = s.iloc[-per_year:].max()
    eq = series(prices, EQUITY_PROXY).loc[:t].pct_change()
    tnx = prices["^TNX"].dropna().loc[:t].diff()
    joined = pd.concat([daily.rename("a"), eq.rename("eq"), tnx.rename("y")], axis=1, sort=True).dropna().iloc[-60:]
    return {
        "ret_1w": _ret(s, t, 7), "ret_4w": _ret(s, t, 28), "ret_12w": _ret(s, t, 84), "ret_26w": _ret(s, t, 182),
        "dist_sma20": s.iloc[-1] / sma[20] - 1, "dist_sma50": s.iloc[-1] / sma[50] - 1,
        "dist_sma200": s.iloc[-1] / sma[200] - 1, "sma50_over_sma200": sma[50] / sma[200] - 1,
        "drawdown_52w": s.iloc[-1] / hi52 - 1,
        "rsi14": _rsi(s),
        "boll_z20": (s.iloc[-1] - sma[20]) / s.iloc[-20:].std(),
        "ret_1w_z": (wk_rets.iloc[-1] - wk_rets.mean()) / wk_rets.std(),
        "last10_daily": [round(x * 100, 2) for x in daily.iloc[-10:]],
        "weekly_index": [round(x, 1) for x in (weekly / weekly.iloc[0] * 100)],
        "vol20_ann": vol20, "vol20_pctile_1y": _pct_rank(vol_hist.dropna(), vol20),
        "max_dd_3m": float((s.iloc[-63:] / s.iloc[-63:].cummax() - 1).min()),
        "corr60_equity": float(joined["a"].corr(joined["eq"])),
        "corr60_yields": float(joined["a"].corr(joined["y"])),
    }


def macro_features(prices: pd.DataFrame, t: pd.Timestamp) -> dict:
    vix = prices["^VIX"].dropna().loc[:t]
    tnx = prices["^TNX"].dropna().loc[:t]
    dxy = prices["DX-Y.NYB"].dropna().loc[:t]
    eq = series(prices, EQUITY_PROXY).loc[:t]
    # Levels are shown as 1-year percentiles, not raw values, so the date can't be inferred from them.
    return {
        "vix_pctile_1y": _pct_rank(vix.iloc[-252:], vix.iloc[-1]),
        "vix_chg_4w_pct": _ret(vix, t, 28),
        "us10y_pctile_1y": _pct_rank(tnx.iloc[-252:], tnx.iloc[-1]),
        "us10y_chg_4w_bp": float((tnx.iloc[-1] - tnx.loc[: t - pd.Timedelta(days=28)].iloc[-1]) * 100),
        "dollar_chg_4w": _ret(dxy, t, 28),
        "dollar_chg_12w": _ret(dxy, t, 84),
        "equity_ret_12w": _ret(eq, t, 84),
        "equity_above_sma200": bool(eq.iloc[-1] > eq.iloc[-200:].mean()),
    }


def make_case(prices: pd.DataFrame, ticker: str, t: pd.Timestamp, macro: dict | None = None,
              with_label: bool = True) -> dict:
    code, klass = ASSETS[ticker]
    return {"id": f"{ticker}_{t.date()}", "ticker": ticker, "code": code, "asset_class": klass,
            "date": str(t.date()), "features": asset_features(prices, ticker, t),
            "macro": macro or macro_features(prices, t),
            "fwd_ret": forward_return(prices, ticker, t) if with_label else None}


def build_cases(prices: pd.DataFrame, start: str, end: str) -> list[dict]:
    """One case = one (asset, decision date) with features and the hidden label."""
    cases = []
    for t in decision_dates(start, end):
        macro = macro_features(prices, t)
        cases.extend(make_case(prices, ticker, t, macro) for ticker in ASSETS)
    return cases
