"""Every system and ablation as a {case_id: position in [-1, 1]} map, built from cached agent outputs."""
from __future__ import annotations

import numpy as np

from .pipeline import ACTIONS, council_position

# Adaptive debate: skip the debate when the three analysts agree on direction with mean confidence >= this.
CONSENSUS_CONF = 0.6


def _sign(x: float) -> float:
    return float(np.sign(x))


def rule_based(cases: list[dict]) -> dict[str, dict[str, float]]:
    return {
        "Buy and hold": {c["id"]: 1.0 for c in cases},
        "12-week momentum rule": {c["id"]: _sign(c["features"]["ret_12w"]) for c in cases},
        "SMA50/200 trend rule": {c["id"]: _sign(c["features"]["sma50_over_sma200"]) for c in cases},
    }


def single_agent(single: dict[str, dict]) -> dict[str, dict[str, float]]:
    first = {i: ACTIONS[r["single"][0]["action"]] * r["single"][0]["size"] for i, r in single.items()}
    first_dir = {i: float(ACTIONS[r["single"][0]["action"]]) for i, r in single.items()}
    sc, sc_dir = {}, {}
    for i, r in single.items():
        votes = [ACTIONS[s["action"]] for s in r["single"]]
        d = _sign(sum(votes))
        sizes = [s["size"] for s in r["single"] if ACTIONS[s["action"]] == d]
        sc_dir[i] = d
        sc[i] = d * (float(np.mean(sizes)) if sizes else 0.0)
    k = len(next(iter(single.values()))["single"])
    return {"Single agent": first, "Single agent (direction only)": first_dir,
            f"Single agent x{k} self-consistency": sc, f"Single agent x{k} SC (direction only)": sc_dir}


def is_consensus(analysts: dict) -> bool:
    signs = {_sign(a["signal"]) for a in analysts.values()}
    conf = np.mean([a["confidence"] for a in analysts.values()])
    return len(signs) == 1 and 0.0 not in signs and conf >= CONSENSUS_CONF


def council_variants(council: dict[str, dict]) -> dict[str, dict[str, float]]:
    out = {name: {} for name in ("Full council", "Council, no risk manager (direction only)",
                                 "Council, no debate (direction only)", "Council, adaptive debate (direction only)",
                                 "Analyst vote only (no PM, no debate)", "Trend analyst alone",
                                 "Mean-reversion analyst alone", "Macro analyst alone")}
    for i, r in council.items():
        a = r["analysts"]
        out["Full council"][i] = council_position(r)
        out["Council, no risk manager (direction only)"][i] = float(ACTIONS[r["pm"]["action"]])
        out["Council, no debate (direction only)"][i] = float(ACTIONS[r["pm_nodebate"]["action"]])
        pick = r["pm_nodebate"] if is_consensus(a) else r["pm"]
        out["Council, adaptive debate (direction only)"][i] = float(ACTIONS[pick["action"]])
        out["Analyst vote only (no PM, no debate)"][i] = _sign(sum(x["signal"] * x["confidence"] for x in a.values()))
        out["Trend analyst alone"][i] = _sign(a["trend"]["signal"])
        out["Mean-reversion analyst alone"][i] = _sign(a["reversion"]["signal"])
        out["Macro analyst alone"][i] = _sign(a["macro"]["signal"])
    return out


def track_variants(track: dict[str, dict]) -> dict[str, dict[str, float]]:
    full = {i: council_position(r) for i, r in track.items()}
    direction = {i: float(ACTIONS[r["pm"]["action"]]) for i, r in track.items()}
    return {"Council + track-record PM": full, "Council + track-record PM (direction only)": direction}


# LLM calls per decision for each system (for the efficiency table).
CALLS = {"Full council": 7, "Council, no risk manager (direction only)": 6, "Council, no debate (direction only)": 4,
         "Analyst vote only (no PM, no debate)": 3, "Trend analyst alone": 1, "Mean-reversion analyst alone": 1,
         "Macro analyst alone": 1, "Council + track-record PM": 7, "Single agent": 1, "Single agent (direction only)": 1}
