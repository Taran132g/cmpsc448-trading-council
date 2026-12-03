"""Orchestration: the council (analysts -> bull/bear debate -> PM -> risk manager) and the single-agent baseline."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from . import agents as A
from .llm import call

ACTIONS = {"long": 1, "short": -1, "flat": 0}


def _clip(x, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(x)))
    except (TypeError, ValueError):
        return default


def _usage(res: dict) -> dict:
    return {"in": res.get("in_tokens", 0), "out": res.get("out_tokens", 0), "cost": res.get("cost_usd", 0.0)}


def clean_analyst(j: dict) -> dict:
    return {"signal": _clip(j.get("signal"), -1, 1, 0.0), "confidence": _clip(j.get("confidence"), 0, 1, 0.0),
            "summary": str(j.get("summary", ""))[:400]}


def clean_debate(j: dict) -> dict:
    return {"argument": str(j.get("argument", ""))[:600], "strength": _clip(j.get("strength"), 0, 1, 0.0)}


def clean_pm(j: dict) -> dict:
    action = str(j.get("action", "flat")).lower().strip()
    return {"action": action if action in ACTIONS else "flat",
            "conviction": _clip(j.get("conviction"), 0, 1, 0.0), "rationale": str(j.get("rationale", ""))[:400]}


def clean_risk(j: dict) -> dict:
    veto = j.get("veto") in (True, "true", "True", 1)
    return {"size": _clip(j.get("size"), 0, 1, 0.0), "veto": veto, "reason": str(j.get("reason", ""))[:300]}


def clean_single(j: dict) -> dict:
    pm = clean_pm({**j, "conviction": j.get("size")})
    return {"action": pm["action"], "size": pm["conviction"], "rationale": str(j.get("rationale", ""))[:400]}


def _ask(system: str, prompt: str, cleaner, sample: int = 0) -> tuple[dict, dict]:
    res = call(system, prompt, sample=sample)
    return cleaner(res["json"]), _usage(res)


def run_council(case: dict, on_step=None) -> dict:
    """Full council for one case. `on_step(name, output)` is an optional hook used by the live demo."""
    step = on_step or (lambda *_: None)
    usage = {}
    with ThreadPoolExecutor(3) as pool:
        futs = {r: pool.submit(_ask, A.ROLES[r], A.analyst_prompt(r, case), clean_analyst) for r in A.ROLES}
        analysts = {}
        for r, f in futs.items():
            analysts[r], usage[r] = f.result()
            step(r, analysts[r])

        dp = A.debate_prompt(case, analysts)
        bull_f = pool.submit(_ask, A.BULL, dp, clean_debate)
        bear_f = pool.submit(_ask, A.BEAR, dp, clean_debate)
        # The no-debate PM is only used by the ablation / adaptive-debate analysis; it runs in parallel.
        nodebate_f = pool.submit(_ask, A.PM, A.pm_prompt(case, analysts, None), clean_pm)
        (bull, usage["bull"]), (bear, usage["bear"]) = bull_f.result(), bear_f.result()
        debate = {"bull": bull, "bear": bear}
        step("bull", bull)
        step("bear", bear)
        pm, usage["pm"] = _ask(A.PM, A.pm_prompt(case, analysts, debate), clean_pm)
        step("pm", pm)
        pm_nodebate, usage["pm_nodebate"] = nodebate_f.result()

    risk, usage["risk"] = _ask(A.RISK, A.risk_prompt(case, pm), clean_risk)
    step("risk", risk)
    return {"analysts": analysts, "debate": debate, "pm": pm, "pm_nodebate": pm_nodebate,
            "risk": risk, "usage": usage}


def council_position(out: dict) -> float:
    pm, risk = out["pm"], out["risk"]
    if risk["veto"]:
        return 0.0
    return ACTIONS[pm["action"]] * risk["size"]


def run_single(case: dict, samples: int = 1) -> list[dict]:
    outs = []
    for k in range(samples):
        o, u = _ask(A.SINGLE, A.single_prompt(case), clean_single, sample=k)
        outs.append({**o, "usage": u})
    return outs
