"""Optimization: give the PM each analyst's trailing track record (only weeks whose outcome is already known)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from . import agents as A
from .pipeline import _ask, clean_pm, clean_risk

MIN_CALLS = 12  # don't show a record until an analyst has this many scored calls


def trailing_records(council: dict[str, dict], cases: dict[str, dict]) -> dict[str, dict]:
    """{case_id: {role: {"hits", "n"}}} using only cases from strictly earlier decision dates.

    A case dated t is scored at t + 1 week, which is <= the next decision date, so there is no look-ahead.
    """
    by_date = defaultdict(list)
    for i in council:
        by_date[cases[i]["date"]].append(i)
    tally = {r: {"hits": 0, "n": 0} for r in A.ROLES}
    out = {}
    for d in sorted(by_date):
        snap = {r: dict(t) for r, t in tally.items() if t["n"] >= MIN_CALLS}
        for i in by_date[d]:
            out[i] = snap
        for i in by_date[d]:
            ret = cases[i]["fwd_ret"]
            for r, a in council[i]["analysts"].items():
                if np.sign(a["signal"]) != 0 and ret != 0:
                    tally[r]["n"] += 1
                    tally[r]["hits"] += int(np.sign(a["signal"]) == np.sign(ret))
    return out


def run_track_pm(case: dict, row: dict, track: dict) -> dict:
    pm, u_pm = _ask(A.PM, A.pm_track_prompt(case, row["analysts"], row["debate"], track), clean_pm)
    risk, u_risk = _ask(A.RISK, A.risk_prompt(case, pm), clean_risk)
    return {"pm": pm, "risk": risk, "track": track, "usage": {"pm": u_pm, "risk": u_risk}}
