import numpy as np
import pandas as pd
import pytest

from council import backtest as bt
from council import data
from council.llm import parse_json
from council.pipeline import clean_pm, clean_risk, clean_single, council_position
from council.strategies import is_consensus, single_agent


@pytest.fixture(scope="module")
def prices():
    idx = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    rng = np.random.default_rng(0)
    cols = list(data.ASSETS) + list(data.MACRO)
    walk = np.exp(np.cumsum(rng.normal(0, 0.01, (len(idx), len(cols))), axis=0)) * 100
    return pd.DataFrame(walk, index=idx, columns=cols)


def test_features_do_not_look_ahead(prices):
    t = pd.Timestamp("2022-06-03")
    before = data.asset_features(prices, "SPY", t)
    future_changed = prices.copy()
    future_changed.loc[future_changed.index > t] *= 3  # wreck everything after t
    after = data.asset_features(future_changed, "SPY", t)
    assert before == after
    assert data.macro_features(prices, t) == data.macro_features(future_changed, t)


def test_forward_return_is_next_friday_close(prices):
    t = pd.Timestamp("2022-06-03")
    expected = prices.loc["2022-06-10", "GLD"] / prices.loc[t, "GLD"] - 1
    assert data.forward_return(prices, "GLD", t) == pytest.approx(expected)


def test_decision_dates_leave_room_for_label():
    dates = data.decision_dates("2025-08-01", "2025-08-29")
    assert dates[0] == pd.Timestamp("2025-08-01") and dates[-1] == pd.Timestamp("2025-08-22")


def test_parse_json_handles_fences_and_chatter():
    assert parse_json('Sure!\n```json\n{"action": "long", "conviction": 0.7}\n```') == {"action": "long", "conviction": 0.7}
    with pytest.raises(ValueError):
        parse_json("no json here")


def test_cleaners_clip_and_default():
    assert clean_pm({"action": "BUY", "conviction": 5})["action"] == "flat"
    assert clean_pm({"action": "Long", "conviction": 5})["conviction"] == 1.0
    assert clean_risk({"size": "abc", "veto": "true"}) == {"size": 0.0, "veto": True, "reason": ""}
    assert clean_single({"action": "short", "size": 0.4})["size"] == 0.4


def test_council_position_respects_veto_and_direction():
    out = {"pm": {"action": "short"}, "risk": {"size": 0.5, "veto": False}}
    assert council_position(out) == -0.5
    out["risk"]["veto"] = True
    assert council_position(out) == 0.0


def test_consensus_requires_same_sign_and_confidence():
    a = {"trend": {"signal": 0.5, "confidence": 0.8}, "reversion": {"signal": 0.2, "confidence": 0.6},
         "macro": {"signal": 0.1, "confidence": 0.7}}
    assert is_consensus(a)
    assert not is_consensus({**a, "macro": {"signal": -0.1, "confidence": 0.7}})
    assert not is_consensus({k: {**v, "confidence": 0.3} for k, v in a.items()})


def test_self_consistency_majority_vote():
    single = {"x": {"single": [{"action": "long", "size": 0.4}, {"action": "long", "size": 0.8},
                               {"action": "short", "size": 1.0}]}}
    s = single_agent(single)
    assert s["Single agent x3 self-consistency"]["x"] == pytest.approx(0.6)
    assert s["Single agent x3 SC (direction only)"]["x"] == 1.0


def _cases():
    return [{"id": f"{t}_{d}", "ticker": t, "date": d, "fwd_ret": r}
            for t, d, r in [("A", "w1", 0.10), ("B", "w1", -0.02), ("A", "w2", -0.05), ("B", "w2", 0.04)]]


def test_portfolio_returns_with_costs():
    pos = {"A_w1": 1, "B_w1": -1, "A_w2": 1, "B_w2": 1}
    r = bt.portfolio_returns(pos, _cases())
    c = bt.COST_BPS / 1e4
    assert r["w1"] == pytest.approx(((0.10 - c) + (0.02 - c)) / 2)
    assert r["w2"] == pytest.approx(((-0.05) + (0.04 - 2 * c)) / 2)  # B flips short->long: turnover 2


def test_hit_rate_ignores_flat_and_metrics():
    hr, n = bt.hit_rate({"A_w1": 1, "B_w1": 0, "A_w2": 1, "B_w2": 1}, _cases())
    assert (hr, n) == (pytest.approx(2 / 3), 3)
    assert bt.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    assert bt.binom_p_greater_half(10, 10) == pytest.approx(1 / 1024)


def test_trailing_records_only_use_past_weeks():
    from council.trackrecord import MIN_CALLS, trailing_records
    cases, council = {}, {}
    for w in range(20):
        i = f"A_{w:02d}"
        cases[i] = {"date": f"2025-{w:02d}", "fwd_ret": 0.01}
        council[i] = {"analysts": {"trend": {"signal": 1.0}, "reversion": {"signal": -1.0}, "macro": {"signal": 0.0}}}
    rec = trailing_records(council, cases)
    assert rec["A_00"] == {} and rec[f"A_{MIN_CALLS - 1:02d}"] == {}
    assert rec[f"A_{MIN_CALLS:02d}"]["trend"] == {"hits": MIN_CALLS, "n": MIN_CALLS}
    assert rec["A_19"]["reversion"] == {"hits": 0, "n": 19} and "macro" not in rec["A_19"]
