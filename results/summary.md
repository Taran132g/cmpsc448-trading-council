# Results (414 asset-weeks, 2025-08-01 to 2026-11-20)

| System | Total ret | Sharpe | Max DD | Hit rate | p (hit>50%) | Coverage | Avg |pos| |
|---|---|---|---|---|---|---|---|
| Buy and hold | +2.7% | 0.21 | -14.5% | 53.4% | 0.092 | 100% | 1.00 |
| 12-week momentum rule | +4.7% | 0.32 | -19.2% | 53.4% | 0.092 | 100% | 1.00 |
| SMA50/200 trend rule | +4.7% | 0.34 | -11.9% | 54.1% | 0.052 | 100% | 1.00 |
| Single agent | +5.7% | 0.87 | -2.9% | 55.5% | 0.045 | 61% | 0.39 |
| Single agent (direction only) | +9.8% | 0.95 | -4.7% | 55.5% | 0.045 | 61% | 0.61 |
| Single agent x5 self-consistency | +4.4% | 0.64 | -3.5% | 54.9% | 0.063 | 65% | 0.41 |
| Single agent x5 SC (direction only) | +6.5% | 0.60 | -6.6% | 54.9% | 0.063 | 65% | 0.65 |
| Full council | +1.2% | 0.19 | -5.0% | 55.9% | 0.028 | 68% | 0.46 |
| Council, no risk manager (direction only) | -0.2% | 0.02 | -8.5% | 55.9% | 0.028 | 68% | 0.68 |
| Council, no debate (direction only) | +1.1% | 0.14 | -8.9% | 54.6% | 0.073 | 66% | 0.66 |
| Council, adaptive debate (direction only) | -0.2% | 0.02 | -8.5% | 55.9% | 0.028 | 68% | 0.68 |
| Analyst vote only (no PM, no debate) | -2.4% | -0.10 | -13.0% | 52.2% | 0.202 | 100% | 1.00 |
| Trend analyst alone | +13.3% | 0.94 | -5.7% | 53.9% | 0.064 | 100% | 1.00 |
| Mean-reversion analyst alone | -7.5% | -0.40 | -18.4% | 47.7% | 0.837 | 100% | 1.00 |
| Macro analyst alone | -3.7% | -0.16 | -13.5% | 53.6% | 0.077 | 100% | 1.00 |
| Council + track-record PM | +2.8% | 0.43 | -3.4% | 56.0% | 0.021 | 72% | 0.46 |
| Council + track-record PM (direction only) | +1.3% | 0.15 | -7.6% | 56.0% | 0.021 | 72% | 0.72 |


## Bootstrap Sharpe differences (10k paired resamples of weeks)

| Comparison | Diff | 95% lo | 95% hi |
|---|---|---|---|
| Council + track-record PM vs Full council | +0.23 | -0.21 | +0.77 |
| Council + track-record PM vs Single agent | -0.44 | -1.98 | +1.14 |
| Full council vs Single agent | -0.68 | -2.19 | +0.82 |
| Full council vs Single agent x5 self-consistency | -0.45 | -1.93 | +1.03 |
| Full council vs Buy and hold | -0.01 | -2.17 | +1.97 |
| Full council vs 12-week momentum rule | -0.12 | -1.94 | +1.75 |
| Council, no risk manager (direction only) vs Single agent x5 SC (direction only) | -0.58 | -2.20 | +1.04 |
| Council, no risk manager (direction only) vs Council, no debate (direction only) | -0.12 | -0.77 | +0.46 |
| Council, no risk manager (direction only) vs Analyst vote only (no PM, no debate) | +0.12 | -1.34 | +1.71 |


## Per-asset hit rate

|         |   Full council |   Council + track-record PM |   Single agent |
|:--------|---------------:|----------------------------:|---------------:|
| SPY     |           0.60 |                        0.61 |           0.59 |
| QQQ     |           0.58 |                        0.61 |           0.59 |
| IWM     |           0.56 |                        0.58 |           0.59 |
| TLT     |           0.49 |                        0.47 |           0.40 |
| GLD     |           0.66 |                        0.63 |           0.68 |
| BTC-USD |           0.41 |                        0.41 |           0.45 |


## Collaboration

```
{
 "n": 414,
 "analyst_disagreement_rate": 0.8381642512077294,
 "consensus_rate": 0.13285024154589373,
 "pm_hit_when_disagree": [
  0.5373831775700935,
  214
 ],
 "vote_hit_when_disagree": [
  0.5014409221902018,
  347
 ],
 "pm_hit_when_agree": [
  0.6268656716417911,
  67
 ],
 "debate_changed_rate": 0.13526570048309178,
 "debate_changed_n": 56,
 "after_debate_hit_on_changed": [
  0.5625,
  32
 ],
 "before_debate_hit_on_changed": [
  0.4166666666666667,
  24
 ],
 "pm_flat_rate": 0.321256038647343,
 "pm_nodebate_flat_rate": 0.34057971014492755,
 "pm_long_rate": 0.48792270531400966,
 "pm_short_rate": 0.19082125603864733,
 "veto_rate": 0.00966183574879227,
 "vetoed_n": 0,
 "vetoed_would_have_hit": [
  NaN,
  0
 ],
 "pm_follows_vote_rate": 0.6521739130434783,
 "mean_bull_strength": 0.5301449275362319,
 "mean_bear_strength": 0.5304830917874396,
 "corr_size_absret": -0.16383160750760764
}
```

Adaptive debate average calls per decision: 5.73


## Cost per decision

```
{
 "Full council": {
  "calls": 7,
  "in_tokens": 4817.260869565217,
  "out_tokens": 765.3067632850242,
  "usd": 0.008643794685990337
 },
 "Single agent": {
  "calls": 1,
  "in_tokens": 1188.2777777777778,
  "out_tokens": 124.7536231884058,
  "usd": 0.001814596618357488
 },
 "Single agent x5 self-consistency": {
  "calls": 5,
  "in_tokens": 6032.944444444444,
  "out_tokens": 626.6980676328502,
  "usd": 0.009174074879227053
 }
}
```

## Leakage probe (pre-cutoff 2022 window, single agent, direction only)

| System | Total ret | Sharpe | Max DD | Hit rate | Coverage | Avg |pos| |
|---|---|---|---|---|---|---|
| anon | -4.9% | -1.58 | -4.8% | 40.0% | 28% | 0.28 |
| named | -1.7% | -0.82 | -2.9% | 44.7% | 26% | 0.26 |
