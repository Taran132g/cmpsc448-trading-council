# Trading Council: a multi-agent LLM desk vs a single LLM trader

CMPSC 448 final project. A council of 7 Claude Haiku 4.5 agents (3 specialist analysts, a bull vs bear
debate, a portfolio manager and a risk manager) decides each Friday whether to go long, short or flat on
6 assets for the next week. We compare it against a single agent with the same data, a single agent with
5-sample self-consistency (similar compute), simple trading rules and ablations of the council.

Test window: 69 weeks, 2025-08-01 to 2026-11-20 (after the model's training cutoff), 6 assets
(SPY, QQQ, IWM, TLT, GLD, BTC), 414 decisions. Assets are anonymized and dates hidden in every prompt.

## Setup
```bash
python3.11 -m venv .venv && .venv/bin/pip install pandas numpy yfinance matplotlib markdown pytest
```
The agents call Claude through the `claude` CLI (`claude -p`), so you need Claude Code installed and logged in.
Every call is cached in `cache/llm/`, so reruns are free and resumable.

## Run
```bash
.venv/bin/python run_experiments.py            # council + single agent x5 on the test window (~25 min)
.venv/bin/python run_experiments.py --probe    # memorization probe on a 2022 window
.venv/bin/python analyze.py                    # tables -> results/summary.md, figures -> report/figures/
.venv/bin/python report/make_diagram.py        # architecture figure
.venv/bin/python report/build_pdf.py           # report/report.md -> report/report.pdf
.venv/bin/python -m pytest -q tests
```

## Demo
```bash
.venv/bin/python demo.py SPY                         # live: this week's council call, step by step
.venv/bin/python demo.py BTC-USD --date 2026-03-13   # replay a test week and show what happened
.venv/bin/python demo.py --all                       # this week's call for all 6 assets
```

## Layout
- `council/data.py` prices, decision dates, point-in-time features (no look-ahead, tested)
- `council/agents.py` role prompts and the data slice each agent sees
- `council/pipeline.py` orchestration (analysts -> debate -> PM -> risk) and the single-agent baseline
- `council/llm.py` `claude -p` backend with on-disk cache
- `council/strategies.py` every system and ablation as positions; `council/backtest.py` portfolio + metrics
- `run_experiments.py`, `analyze.py`, `demo.py`, `report/`
