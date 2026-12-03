"""Live demo: watch the council deliberate on one asset, step by step.

  python demo.py SPY                    # this week's call, on fresh prices
  python demo.py BTC-USD --date 2026-03-13   # a past week from the test set, shows what actually happened
  python demo.py --all                  # this week's call for every asset, as a table
"""
from __future__ import annotations

import argparse
import textwrap

import pandas as pd

from council import data
from council.pipeline import ACTIONS, council_position, run_council, run_single

LIVE_CSV = data.ROOT / "data" / "prices_live.csv"
TITLES = {"trend": "Trend analyst", "reversion": "Mean-reversion analyst", "macro": "Macro analyst",
          "bull": "Bull researcher", "bear": "Bear researcher", "pm": "Portfolio manager", "risk": "Risk manager"}


def _wrap(s: str) -> str:
    return textwrap.fill(s, 92, initial_indent="    ", subsequent_indent="    ")


def show(step: str, out: dict) -> None:
    print(f"\n[{TITLES[step]}]")
    if "signal" in out:
        print(f"    signal {out['signal']:+.2f}   confidence {out['confidence']:.2f}")
        print(_wrap(out["summary"]))
    elif "argument" in out:
        print(f"    self-rated strength {out['strength']:.2f}")
        print(_wrap(out["argument"]))
    elif "action" in out:
        print(f"    >>> {out['action'].upper()}   conviction {out['conviction']:.2f}")
        print(_wrap(out["rationale"]))
    else:
        print(f"    size {out['size']:.2f}   veto {'YES' if out['veto'] else 'no'}")
        print(_wrap(out["reason"]))


def _lean(signal: float) -> str:
    if abs(signal) < 0.2:
        return "was roughly neutral"
    return f"leaned {'long' if signal > 0 else 'short'}"


def summary(ticker: str, case: dict, out: dict, pos: float, single: dict) -> str:
    """Plain-English recap of the deliberation, built from the agents' outputs (no extra LLM call)."""
    a, pm, risk, f = out["analysts"], out["pm"], out["risk"], case["features"]
    names = {"trend": "trend", "reversion": "mean-reversion", "macro": "macro"}
    views = "; ".join(f"the {names[r]} analyst {_lean(x['signal'])} ({x['signal']:+.2f}, confidence {x['confidence']:.2f})"
                      for r, x in a.items())
    side = "long" if pos > 0 else "short" if pos < 0 else "flat"
    text = (f"Summary: for the week after {case['date']}, the council's answer for {ticker} is "
            f"{side.upper()}" + (f" at {abs(pos):.0%} of a full position. " if pos else ". ")
            + f"Breaking it down: {views}. The bull case rated itself {out['debate']['bull']['strength']:.2f} and the "
            f"bear case {out['debate']['bear']['strength']:.2f}, so the portfolio manager called "
            f"{pm['action'].upper()} with {pm['conviction']:.2f} conviction. ")
    if risk["veto"]:
        text += "The risk manager vetoed the trade, so the council stays out. "
    elif pm["action"] != "flat":
        text += (f"The risk manager kept the direction but set the size to {risk['size']:.2f}, given volatility at the "
                 f"{f['vol20_pctile_1y']:.0f}th percentile of the last year and a {f['drawdown_52w']:.1%} distance from "
                 "the 52-week high. ")
    s_side = single["action"]
    agree = (s_side == pm["action"])
    text += (f"The single-agent baseline {'agrees' if agree else 'disagrees'}: it would go {s_side.upper()}"
             + (f" at size {single['size']:.2f}." if s_side != "flat" else "."))
    if pos < 0:
        text += (" Keep in mind that in the backtest the council's short calls were its weak spot (about 49% right, "
                 "losing money on average), while its long calls were right about 58% of the time.")
    return textwrap.fill(text, 92)


def live_prices() -> pd.DataFrame:
    """Fresh download into a separate file so the experiment's frozen prices.csv is never touched."""
    import yfinance as yf

    tickers = list(data.ASSETS) + list(data.MACRO)
    raw = yf.download(tickers, start="2023-01-01", auto_adjust=True, progress=False)
    close = raw["Close"][tickers].sort_index()
    close.to_csv(LIVE_CSV)
    return close


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker", nargs="?", default="SPY", choices=list(data.ASSETS))
    ap.add_argument("--date", help="a past Friday (YYYY-MM-DD); default = latest close")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()

    if args.date:
        prices, t = data.load_prices(), pd.Timestamp(args.date)
    else:
        prices = live_prices()
        t = prices["SPY"].dropna().index[-1]
    with_label = bool(args.date)

    if args.all:
        print(f"Council calls for the week after {t.date()}\n")
        print(f"{'asset':10} {'council':>16} {'single agent':>16}")
        for tk in data.ASSETS:
            case = data.make_case(prices, tk, t, with_label=False)
            pos = council_position(run_council(case))
            s = run_single(case)[0]
            print(f"{tk:10} {pos:+16.2f} {ACTIONS[s['action']] * s['size']:+16.2f}")
        return

    case = data.make_case(prices, args.ticker, t, with_label=with_label)
    print(f"=== {args.ticker} (agents see it as '{case['code']}: {case['asset_class']}'), decision at close {t.date()} ===")
    out = run_council(case, on_step=show)
    pos = council_position(out)
    single = run_single(case)[0]
    print("\n" + "=" * 60)
    print(f"COUNCIL POSITION: {pos:+.2f}   (single agent: {single['action']} size {single['size']:.2f})")
    used = [u for k, u in out["usage"].items() if k != "pm_nodebate"]  # the no-debate PM is ablation-only
    print(f"Calls: 7   tokens in/out: {sum(u['in'] for u in used)}/{sum(u['out'] for u in used)}")
    if with_label:
        r = case["fwd_ret"]
        print(f"What happened next week: {r * 100:+.2f}%  ->  council P&L {pos * r * 100:+.2f}%")
    print("\n" + summary(args.ticker, case, out, pos, single))


if __name__ == "__main__":
    main()
