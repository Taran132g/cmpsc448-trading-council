"""Run every LLM system over the test window (and the leakage probe). Resumable: all calls are cached.

  python run_experiments.py                 # council + single agent (5 samples) on the test window
  python run_experiments.py --probe         # memorization probe on the pre-cutoff window
  python run_experiments.py --limit 12      # quick pilot on the first 12 cases
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from council import data
from council.llm import LLMError
from council.pipeline import run_council, run_single
from council.trackrecord import run_track_pm, trailing_records

RESULTS = data.ROOT / "results"
log = logging.getLogger("run")


def _run_all(fn, cases: list[dict], workers: int, out_name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    rows, failed, t0 = [], 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        futs = {pool.submit(fn, c): c for c in cases}
        for i, f in enumerate(as_completed(futs), 1):
            c = futs[f]
            try:
                rows.append({"id": c["id"], **f.result()})
            except LLMError as e:
                failed += 1
                log.error("%s failed: %s", c["id"], e)
            if i % 20 == 0:
                log.info("%s %d/%d done (%.0fs)", out_name, i, len(cases), time.time() - t0)
    rows.sort(key=lambda r: r["id"])
    (RESULTS / out_name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    log.info("wrote %s: %d rows, %d failed (rerun to resume)", out_name, len(rows), failed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--track", action="store_true", help="track-record PM optimization (needs council.jsonl)")
    ap.add_argument("--skip", default="", help="comma list: council,single")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    RESULTS.mkdir(exist_ok=True)
    prices = data.load_prices()
    if args.probe:
        cases = data.build_cases(prices, data.PROBE_START, data.PROBE_END)
        (RESULTS / "probe_cases.json").write_text(json.dumps(cases))
        named = [{**c, "reveal": True} for c in cases]
        _run_all(lambda c: {"single": run_single(c, 1)}, cases, args.workers * 2, "probe_anon.jsonl")
        _run_all(lambda c: {"single": run_single(c, 1)}, named, args.workers * 2, "probe_named.jsonl")
        return

    if args.track:
        cases = {c["id"]: c for c in json.loads((RESULTS / "cases.json").read_text())}
        council = {r["id"]: r for r in map(json.loads, (RESULTS / "council.jsonl").read_text().splitlines())}
        tracks = trailing_records(council, cases)
        _run_all(lambda c: run_track_pm(c, council[c["id"]], tracks[c["id"]]),
                 [cases[i] for i in council], args.workers * 2, "council_track.jsonl")
        return

    cases = data.build_cases(prices, data.TEST_START, data.TEST_END)
    cases = cases[: args.limit] if args.limit else cases
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "cases.json").write_text(json.dumps(cases))
    log.info("%d cases (%d weeks x %d assets)", len(cases), len(cases) // len(data.ASSETS), len(data.ASSETS))
    skip = set(args.skip.split(","))
    if "council" not in skip:
        _run_all(run_council, cases, args.workers, "council.jsonl")
    if "single" not in skip:
        _run_all(lambda c: {"single": run_single(c, args.samples)}, cases, args.workers * 2, "single.jsonl")


if __name__ == "__main__":
    main()
