"""Score every system, run the collaboration analyses and draw the report figures.

  python analyze.py      -> results/summary.md, results/metrics.json, report/figures/*.png
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from council import backtest as bt
from council import data
from council.pipeline import ACTIONS
from council.strategies import CALLS, council_variants, is_consensus, rule_based, single_agent, track_variants

RES = data.ROOT / "results"
FIG = data.ROOT / "report" / "figures"


def _load(name: str) -> dict[str, dict]:
    return {r["id"]: r for r in map(json.loads, (RES / name).read_text().splitlines())}


def _fmt_table(rows: list[dict], cols: list[tuple[str, str, str]]) -> str:
    head = "| " + " | ".join(c[1] for c in cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "".join("| " + " | ".join(format(r[c[0]], c[2]) if isinstance(r[c[0]], float) else str(r[c[0]])
                                            for c in cols) + " |\n" for r in rows)


def collaboration_stats(council: dict, cases: dict) -> dict:
    rows = []
    for i, r in council.items():
        a, ret = r["analysts"], cases[i]["fwd_ret"]
        signs = [np.sign(x["signal"]) for x in a.values()]
        rows.append({
            "ret": ret, "disagree": len(set(signs)) > 1, "consensus": is_consensus(a),
            "vote": np.sign(sum(x["signal"] * x["confidence"] for x in a.values())),
            "pm": ACTIONS[r["pm"]["action"]], "pm_nd": ACTIONS[r["pm_nodebate"]["action"]],
            "veto": r["risk"]["veto"], "size": r["risk"]["size"],
            "bull": r["debate"]["bull"]["strength"], "bear": r["debate"]["bear"]["strength"],
        })
    df = pd.DataFrame(rows)

    def hit(pos, ret):
        m = (pos != 0) & (ret != 0)
        return float((np.sign(pos[m]) == np.sign(ret[m])).mean()), int(m.sum())

    dis = df[df.disagree]
    changed = df[df.pm != df.pm_nd]
    vetoed = df[df.veto & (df.pm != 0)]
    out = {
        "n": len(df),
        "analyst_disagreement_rate": float(df.disagree.mean()),
        "consensus_rate": float(df.consensus.mean()),
        "pm_hit_when_disagree": hit(dis.pm, dis.ret), "vote_hit_when_disagree": hit(dis.vote, dis.ret),
        "pm_hit_when_agree": hit(df[~df.disagree].pm, df[~df.disagree].ret),
        "debate_changed_rate": float(len(changed) / len(df)),
        "debate_changed_n": len(changed),
        "after_debate_hit_on_changed": hit(changed.pm, changed.ret),
        "before_debate_hit_on_changed": hit(changed.pm_nd, changed.ret),
        "pm_flat_rate": float((df.pm == 0).mean()), "pm_nodebate_flat_rate": float((df.pm_nd == 0).mean()),
        "pm_long_rate": float((df.pm == 1).mean()), "pm_short_rate": float((df.pm == -1).mean()),
        "veto_rate": float(df.veto.mean()), "vetoed_n": len(vetoed),
        "vetoed_would_have_hit": hit(vetoed.pm, vetoed.ret),
        "pm_follows_vote_rate": float((df.pm == df.vote).mean()),
        "mean_bull_strength": float(df.bull.mean()), "mean_bear_strength": float(df.bear.mean()),
        "corr_size_absret": float(np.corrcoef(df["size"], df.ret.abs())[0, 1]),
    }
    return out


def cost_stats(council: dict, single: dict) -> dict:
    def tot(us):
        return sum(u["in"] for u in us), sum(u["out"] for u in us), sum(u["cost"] for u in us)

    c_stages = ("trend", "reversion", "macro", "bull", "bear", "pm", "risk")
    c = [tot([r["usage"][s] for s in c_stages]) for r in council.values()]
    s1 = [tot([r["single"][0]["usage"]]) for r in single.values()]
    sk = [tot([x["usage"] for x in r["single"]]) for r in single.values()]
    k = len(next(iter(single.values()))["single"])
    mean = lambda xs, j: float(np.mean([x[j] for x in xs]))  # noqa: E731
    return {name: {"calls": calls, "in_tokens": mean(xs, 0), "out_tokens": mean(xs, 1), "usd": mean(xs, 2)}
            for name, calls, xs in (("Full council", 7, c), ("Single agent", 1, s1),
                                    (f"Single agent x{k} self-consistency", k, sk))}


def figures(series: dict[str, pd.Series], table: pd.DataFrame, per_asset: pd.DataFrame) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "font.family": "serif"})
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for name, style in (("Full council", "k-"), ("Council + track-record PM", "k-."), ("Single agent", "k--"),
                        ("Single agent x5 self-consistency", "k:"), ("Buy and hold", "0.6"),
                        ("12-week momentum rule", "0.75")):
        if name in series:
            ax.plot(pd.to_datetime(series[name].index), (1 + series[name]).cumprod(), style, label=name, lw=1.3)
    ax.set_ylabel("growth of $1 (equal-weight book)")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "equity_curves.png", dpi=200)
    plt.close(fig)

    t = table.sort_values("sharpe")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.barh(t.system, t.sharpe, color=["k" if "ouncil" in s else "0.6" for s in t.system])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("annualized Sharpe ratio (test window, after costs)")
    fig.tight_layout()
    fig.savefig(FIG / "sharpe_bars.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3))
    per_asset.plot.bar(ax=ax, color=["k", "0.45", "0.8"], width=0.75)
    ax.set_ylabel("hit rate"), ax.axhline(0.5, color="k", lw=0.6, ls="--")
    ax.set_xlabel(""), ax.tick_params(axis="x", rotation=0), ax.set_ylim(0, 0.85)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "per_asset_hit.png", dpi=200)
    plt.close(fig)


def probe_stats() -> dict | None:
    if not (RES / "probe_named.jsonl").exists():
        return None
    cases = {c["id"]: c for c in json.loads((RES / "probe_cases.json").read_text())}
    res = {}
    for name in ("anon", "named"):
        rows = _load(f"probe_{name}.jsonl")
        pos = {i: float(ACTIONS[r["single"][0]["action"]]) for i, r in rows.items()}
        res[name] = bt.summarize(name, pos, list(cases.values()))
    return res


def main() -> None:
    cases_l = json.loads((RES / "cases.json").read_text())
    cases = {c["id"]: c for c in cases_l}
    council, single = _load("council.jsonl"), _load("single.jsonl")
    ids = sorted(set(council) & set(single))
    cl = [cases[i] for i in ids]
    print(f"{len(ids)} cases scored ({len(cases)} built)")

    systems = {**rule_based(cl), **single_agent({i: single[i] for i in ids}),
               **council_variants({i: council[i] for i in ids})}
    if (RES / "council_track.jsonl").exists():
        track = _load("council_track.jsonl")
        systems.update(track_variants({i: track[i] for i in ids}))
    table = pd.DataFrame([bt.summarize(n, p, cl) for n, p in systems.items()])
    series = {n: bt.portfolio_returns(p, cl) for n, p in systems.items()}

    sig = []
    if "Council + track-record PM" in series:
        for other in ("Full council", "Single agent"):
            d, lo, hi = bt.bootstrap_sharpe_diff(series["Council + track-record PM"], series[other])
            sig.append({"comparison": f"Council + track-record PM vs {other}", "sharpe_diff": d, "ci_lo": lo, "ci_hi": hi})
    for other in ("Single agent", "Single agent x5 self-consistency", "Buy and hold", "12-week momentum rule"):
        d, lo, hi = bt.bootstrap_sharpe_diff(series["Full council"], series[other])
        sig.append({"comparison": f"Full council vs {other}", "sharpe_diff": d, "ci_lo": lo, "ci_hi": hi})
    for a, b in (("Council, no risk manager (direction only)", "Single agent x5 SC (direction only)"),
                 ("Council, no risk manager (direction only)", "Council, no debate (direction only)"),
                 ("Council, no risk manager (direction only)", "Analyst vote only (no PM, no debate)")):
        d, lo, hi = bt.bootstrap_sharpe_diff(series[a], series[b])
        sig.append({"comparison": f"{a} vs {b}", "sharpe_diff": d, "ci_lo": lo, "ci_hi": hi})
    for r in table.itertuples():
        hits = round(r.hit_rate * r.n_calls) if r.n_calls else 0
        table.loc[r.Index, "p_hit"] = bt.binom_p_greater_half(hits, r.n_calls)

    per_asset = {}
    for name in ("Full council", "Council + track-record PM", "Single agent"):
        per_asset[name] = {t: bt.hit_rate(systems[name], [c for c in cl if c["ticker"] == t])[0]
                           for t in data.ASSETS}
    per_asset = pd.DataFrame(per_asset)
    collab, cost = collaboration_stats({i: council[i] for i in ids}, cases), cost_stats(
        {i: council[i] for i in ids}, {i: single[i] for i in ids})
    adaptive_calls = 4 * collab["consensus_rate"] + 6 * (1 - collab["consensus_rate"])
    probe = probe_stats()
    figures(series, table, per_asset)

    cols = [("system", "System", ""), ("total_return", "Total ret", "+.1%"), ("sharpe", "Sharpe", ".2f"),
            ("max_dd", "Max DD", ".1%"), ("hit_rate", "Hit rate", ".1%"), ("p_hit", "p (hit>50%)", ".3f"),
            ("coverage", "Coverage", ".0%"), ("avg_abs_pos", "Avg |pos|", ".2f")]
    md = [f"# Results ({len(ids)} asset-weeks, {cl[0]['date']} to {cl[-1]['date']})\n",
          _fmt_table(table.to_dict("records"), cols),
          "\n## Bootstrap Sharpe differences (10k paired resamples of weeks)\n",
          _fmt_table(sig, [("comparison", "Comparison", ""), ("sharpe_diff", "Diff", "+.2f"),
                           ("ci_lo", "95% lo", "+.2f"), ("ci_hi", "95% hi", "+.2f")]),
          "\n## Per-asset hit rate\n", per_asset.to_markdown(floatfmt=".2f"),
          "\n\n## Collaboration\n", "```\n" + json.dumps(collab, indent=1) + "\n```",
          f"\nAdaptive debate average calls per decision: {adaptive_calls:.2f}\n",
          "\n## Cost per decision\n", "```\n" + json.dumps(cost, indent=1) + "\n```"]
    if probe:
        md += ["\n## Leakage probe (pre-cutoff 2022 window, single agent, direction only)\n",
               _fmt_table(list(probe.values()), [c for c in cols if c[0] != "p_hit"])]
    (RES / "summary.md").write_text("\n".join(md))
    (RES / "metrics.json").write_text(json.dumps({"table": table.to_dict("records"), "significance": sig,
                                                  "per_asset": per_asset.to_dict(), "collaboration": collab,
                                                  "cost": cost, "adaptive_calls": adaptive_calls, "probe": probe,
                                                  "calls": CALLS}, indent=1, default=float))
    print((RES / "summary.md").read_text())


if __name__ == "__main__":
    main()
