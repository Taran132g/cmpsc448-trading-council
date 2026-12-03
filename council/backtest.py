"""Turn per-case positions into a weekly equal-weight portfolio and score it."""
from __future__ import annotations

import numpy as np
import pandas as pd

COST_BPS = 5  # per unit of position change, each side
WEEKS_PER_YEAR = 52


def portfolio_returns(positions: dict[str, float], cases: list[dict]) -> pd.Series:
    """Weekly return of an equal-weight book over all assets, net of trading costs."""
    df = pd.DataFrame([{"date": c["date"], "ticker": c["ticker"], "ret": c["fwd_ret"],
                        "pos": positions.get(c["id"], 0.0)} for c in cases])
    df = df.sort_values(["ticker", "date"])
    df["turnover"] = df.groupby("ticker")["pos"].diff().abs().fillna(df["pos"].abs())
    df["pnl"] = df["pos"] * df["ret"] - df["turnover"] * COST_BPS / 1e4
    return df.groupby("date")["pnl"].mean().sort_index()


def sharpe(r: pd.Series | np.ndarray) -> float:
    r = np.asarray(r)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(WEEKS_PER_YEAR)) if sd > 0 else 0.0


def max_drawdown(r: pd.Series) -> float:
    curve = (1 + r).cumprod()
    return float((curve / curve.cummax() - 1).min())


def hit_rate(positions: dict[str, float], cases: list[dict]) -> tuple[float, int]:
    """Share of non-flat calls whose direction matched next week's move."""
    calls = [(positions.get(c["id"], 0.0), c["fwd_ret"]) for c in cases]
    taken = [(p, r) for p, r in calls if p != 0 and r != 0]
    if not taken:
        return float("nan"), 0
    return float(np.mean([np.sign(p) == np.sign(r) for p, r in taken])), len(taken)


def summarize(name: str, positions: dict[str, float], cases: list[dict]) -> dict:
    r = portfolio_returns(positions, cases)
    hr, n = hit_rate(positions, cases)
    return {"system": name, "total_return": float((1 + r).prod() - 1), "ann_vol": float(r.std() * np.sqrt(WEEKS_PER_YEAR)),
            "sharpe": sharpe(r), "max_dd": max_drawdown(r), "hit_rate": hr, "n_calls": n,
            "coverage": n / len(cases), "avg_abs_pos": float(np.mean([abs(positions.get(c["id"], 0)) for c in cases]))}


def bootstrap_sharpe_diff(a: pd.Series, b: pd.Series, n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Paired bootstrap over weeks: (observed Sharpe(a) - Sharpe(b), 2.5% and 97.5% quantiles)."""
    a, b = a.align(b, join="inner")
    av, bv = a.to_numpy(), b.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(av), size=(n, len(av)))
    diffs = np.array([sharpe(av[i]) - sharpe(bv[i]) for i in idx])
    return sharpe(av) - sharpe(bv), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))


def binom_p_greater_half(hits: int, n: int) -> float:
    """One-sided exact binomial p-value for hit rate > 50%."""
    from math import comb
    return float(sum(comb(n, k) for k in range(hits, n + 1)) / 2 ** n) if n else float("nan")
