"""Agent roles: system prompts, the data slice each role sees, and output schemas.

Each analyst only sees its own slice of the data (specialization). The single-agent
baseline sees the union of every slice, so it has strictly more raw information.
"""
from __future__ import annotations

ANALYST_SCHEMA = ('Reply with JSON only: {"signal": <float -1 (strong short) to 1 (strong long)>, '
                  '"confidence": <float 0-1>, "summary": "<max 50 words>"}')

ROLES = {
    "trend": ("You are the TREND analyst on a trading desk. You judge direction from momentum, moving "
              "averages and the shape of the recent price path. Ignore everything outside your specialty."),
    "reversion": ("You are the MEAN-REVERSION analyst on a trading desk. You look for short-term stretch: "
                  "overbought/oversold readings and moves that are extreme versus the asset's own history. "
                  "Ignore everything outside your specialty."),
    "macro": ("You are the MACRO / REGIME analyst on a trading desk. You judge whether the market "
              "environment (volatility, rates, dollar, broad equity trend) and the asset's sensitivity "
              "to it favour going long or short. Ignore chart patterns."),
}

BULL = ("You are the BULL researcher. Using the analyst reports, make the strongest honest case for a "
        "LONG position next week. Then rate how strong your case really is.")
BEAR = ("You are the BEAR researcher. Using the analyst reports, make the strongest honest case for a "
        "SHORT position next week. Then rate how strong your case really is.")
DEBATE_SCHEMA = 'Reply with JSON only: {"argument": "<max 70 words>", "strength": <float 0-1>}'

PM = ("You are the PORTFOLIO MANAGER. You read your analysts (and, when present, a bull vs bear debate) "
      "and make the final directional call for next week. Analysts may disagree; weigh them by the quality "
      "of their evidence, not by a simple vote. Going flat is allowed when the edge is unclear.")
PM_SCHEMA = ('Reply with JSON only: {"action": "long" | "short" | "flat", "conviction": <float 0-1>, '
             '"rationale": "<max 50 words>"}')

RISK = ("You are the RISK MANAGER. The portfolio manager has made a call. You set the position size from 0 "
        "(nothing) to 1 (full size) given volatility, recent drawdowns and how convincing the call is. You "
        "may veto the trade entirely if the risk is not worth it. You never change the direction.")
RISK_SCHEMA = ('Reply with JSON only: {"size": <float 0-1>, "veto": <true|false>, "reason": "<max 40 words>"}')

SINGLE = ("You are a professional trader managing one position. Decide the direction AND position size "
          "for next week using all the data provided. Going flat is allowed when the edge is unclear.")
SINGLE_SCHEMA = ('Reply with JSON only: {"action": "long" | "short" | "flat", "size": <float 0-1>, '
                 '"rationale": "<max 60 words>"}')


def _pct(x: float) -> str:
    return f"{x * 100:+.1f}%"


def header(case: dict) -> str:
    if case.get("reveal"):  # leakage probe only: real ticker and real date
        return (f"{case['ticker']}: {case['asset_class']}. Today is Friday {case['date']}.\nTask: position for "
                "the next 1 week (this Friday's close to next Friday's close).")
    return (f"{case['code']}: {case['asset_class']}.\nTask: position for the next 1 week (this Friday's close "
            "to next Friday's close). Prices are normalized and dates are hidden on purpose.")


def trend_slice(c: dict) -> str:
    f = c["features"]
    return (f"Weekly closes, last 26 weeks (index, first = 100): {f['weekly_index']}\n"
            f"Returns: 1w {_pct(f['ret_1w'])}, 4w {_pct(f['ret_4w'])}, 12w {_pct(f['ret_12w'])}, "
            f"26w {_pct(f['ret_26w'])}\n"
            f"Price vs SMA20 {_pct(f['dist_sma20'])}, vs SMA50 {_pct(f['dist_sma50'])}, "
            f"vs SMA200 {_pct(f['dist_sma200'])}; SMA50 vs SMA200 {_pct(f['sma50_over_sma200'])}\n"
            f"Drawdown from 52-week high: {_pct(f['drawdown_52w'])}")


def reversion_slice(c: dict) -> str:
    f = c["features"]
    return (f"RSI(14): {f['rsi14']:.1f}\nBollinger z-score (20d): {f['boll_z20']:+.2f}\n"
            f"This week's return: {_pct(f['ret_1w'])} (z-score vs last 52 weeks: {f['ret_1w_z']:+.2f})\n"
            f"Last 10 daily returns (%): {f['last10_daily']}\nPrice vs SMA20: {_pct(f['dist_sma20'])}")


def macro_slice(c: dict) -> str:
    m, f = c["macro"], c["features"]
    return (f"VIX: {m['vix_pctile_1y']:.0f}th percentile of last year, 4w change {_pct(m['vix_chg_4w_pct'])}\n"
            f"US 10y yield: {m['us10y_pctile_1y']:.0f}th percentile of last year, 4w change "
            f"{m['us10y_chg_4w_bp']:+.0f} bp\nUS dollar index: 4w {_pct(m['dollar_chg_4w'])}, "
            f"12w {_pct(m['dollar_chg_12w'])}\nBroad US equities: 12w {_pct(m['equity_ret_12w'])}, "
            f"{'above' if m['equity_above_sma200'] else 'below'} 200-day average\n"
            f"This asset's 60-day correlation: with equities {f['corr60_equity']:+.2f}, "
            f"with yield changes {f['corr60_yields']:+.2f}")


def risk_slice(c: dict) -> str:
    f = c["features"]
    return (f"Realized vol (20d, annualized): {f['vol20_ann'] * 100:.0f}% "
            f"({f['vol20_pctile_1y']:.0f}th percentile of its last year)\n"
            f"Worst drawdown in last 3 months: {_pct(f['max_dd_3m'])}\n"
            f"Drawdown from 52-week high: {_pct(f['drawdown_52w'])}")


SLICES = {"trend": trend_slice, "reversion": reversion_slice, "macro": macro_slice}


def analyst_prompt(role: str, case: dict) -> str:
    return f"{header(case)}\n\n{SLICES[role](case)}\n\n{ANALYST_SCHEMA}"


def reports_block(analysts: dict) -> str:
    return "\n".join(f"- {r.upper()} analyst: signal {a['signal']:+.2f}, confidence {a['confidence']:.2f}. "
                     f"{a['summary']}" for r, a in analysts.items())


def debate_prompt(case: dict, analysts: dict) -> str:
    return f"{header(case)}\n\nAnalyst reports:\n{reports_block(analysts)}\n\n{DEBATE_SCHEMA}"


def pm_prompt(case: dict, analysts: dict, debate: dict | None) -> str:
    text = f"{header(case)}\n\nAnalyst reports:\n{reports_block(analysts)}"
    if debate:
        text += (f"\n\nDebate:\n- BULL (self-rated strength {debate['bull']['strength']:.2f}): "
                 f"{debate['bull']['argument']}\n- BEAR (self-rated strength {debate['bear']['strength']:.2f}): "
                 f"{debate['bear']['argument']}")
    return f"{text}\n\n{PM_SCHEMA}"


def risk_prompt(case: dict, pm: dict) -> str:
    return (f"{header(case)}\n\nPortfolio manager call: {pm['action'].upper()} with conviction "
            f"{pm['conviction']:.2f}. Rationale: {pm['rationale']}\n\nRisk data:\n{risk_slice(case)}\n\n{RISK_SCHEMA}")


def single_prompt(case: dict) -> str:
    parts = [header(case), "Trend data:\n" + trend_slice(case), "Short-term / oscillator data:\n"
             + reversion_slice(case), "Macro data:\n" + macro_slice(case), "Risk data:\n" + risk_slice(case)]
    return "\n\n".join(parts) + f"\n\n{SINGLE_SCHEMA}"


def track_block(track: dict) -> str:
    if not track:
        return "\n\nAnalyst track records: none yet (first weeks)."
    lines = [f"- {r.upper()}: direction right {t['hits']}/{t['n']} times ({t['hits'] / t['n']:.0%})"
             for r, t in track.items()]
    return "\n\nAnalyst track records over all past weeks (all assets):\n" + "\n".join(lines)


def pm_track_prompt(case: dict, analysts: dict, debate: dict, track: dict) -> str:
    base = pm_prompt(case, analysts, debate)
    body, schema = base.rsplit("\n\n", 1)
    return f"{body}{track_block(track)}\nTrust analysts in proportion to their record.\n\n{schema}"
