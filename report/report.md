# Trading Council: Does a Team of LLM Agents Trade Better Than One?

CMPSC 448 Final Project, Fall 2026

**Team leader:** Taranveer Singh. **Members:** Taranveer Singh, Spencer Lebiedzinski

Code: https://github.com/Taran132g/cmpsc448-trading-council

## 1. Problem and why multi-agent

Every Friday a trader has to decide what to do with each position for the next week: go long, go short, or stay out, and how big. In a real trading firm this isn't one person's job. Usually there are analysts who each watch a different kind of signal (trend, short term stretch, macro), people whose job is to argue the bull and bear sides, a portfolio manager who makes the call, and a risk manager who can cut the size or block the trade. The question for this project is whether copying that structure with LLM agents actually helps, or whether one LLM that sees all the same data does just as well.

**The task.** For 6 liquid assets (US large cap, tech and small cap equity index funds, long Treasury bonds, gold and bitcoin), at each Friday close the system outputs a position in [-1, 1] for the next week. The ground truth is the actual return from that Friday's close to the next Friday's close, so everything can be scored automatically and there's no human labeling.

**Why multi-agent might help.**

1. *Specialization.* Trend and mean reversion signals often point opposite ways. When one model sees everything at once it tends to average them into a vague answer. Giving each analyst only its own slice forces a clear opinion from each angle.
2. *Structured disagreement.* The bull and bear researchers have to make the best case for each side, so the PM sees the strongest version of the argument it would otherwise ignore.
3. *Separation of direction and size.* Being right on direction and choosing how much risk to take are different skills. A separate risk manager with volatility data can shrink positions when the market is wild without changing the view.
4. *Checks and balances.* The risk manager can veto, like a real desk.

**Why it might not.** More agents means more calls (7 vs 1), more cost, and more places for the LLM to make things up. The PM only sees summaries, so information is lost at each hand-off. A big part of this project is measuring whether the benefit is real or just more compute, so we compare against a single agent that gets the same total number of samples.

**A trap we had to deal with: memorization.** LLMs have read the news. If you ask "SPY on 2022-03-04, long or short?" the model might just remember what happened. To avoid this we (a) only test on weeks *after* the model's training cutoff (Aug 2025 to Nov 2026), (b) hide asset names and dates in every prompt and normalize prices, and (c) run a probe on a 2022 window comparing anonymized prompts against prompts with real tickers and dates (Section 4.5).

## 2. Design and implementation

### 2.1 Agents

![Council architecture](figures/architecture.png)

All agents are Claude Haiku 4.5, called through the Claude Code CLI with extended thinking turned off. Every agent returns a small JSON object, which we parse and validate (out of range numbers are clipped, an unknown action becomes "flat").

| Agent | Sees | Outputs |
|---|---|---|
| Trend analyst | 26 weekly closes (indexed to 100), 1/4/12/26 week returns, distance to 20/50/200 day averages, 50 vs 200 day cross, drawdown from 52 week high | signal in [-1, 1], confidence, 50 word summary |
| Mean-reversion analyst | RSI(14), 20 day Bollinger z-score, this week's return and its z-score vs the last year, last 10 daily returns | same |
| Macro analyst | VIX and 10y yield as 1 year percentiles plus 4 week changes, dollar index 4/12 week change, broad equity trend, the asset's 60 day correlation to equities and to yield changes | same |
| Bull researcher | the three analyst reports | best case for LONG, self-rated strength |
| Bear researcher | the three analyst reports | best case for SHORT, self-rated strength |
| Portfolio manager | analyst reports + debate | long / short / flat, conviction |
| Risk manager | PM call + realized vol (and its percentile), 3 month max drawdown, distance from high | size in [0, 1], veto |

Final position = direction from the PM x size from the risk manager (0 if vetoed).

The analysts only get their own slice of the data. The single-agent baseline gets *all* of the slices in one prompt, so it actually has strictly more raw information than any one analyst. Macro levels are given as percentiles of the last year instead of raw numbers, because a raw value like "VIX 16.4, 10y 4.21%" could let the model guess the date.

### 2.2 Collaboration

The flow is a fixed pipeline with one round of debate:

1. The three analysts run in parallel and independently (no analyst sees another's report, so they can't anchor on each other).
2. Bull and bear researchers both read all three reports and argue opposite sides, in parallel.
3. The PM reads the reports and the debate and makes the call. This is where disagreements get resolved. The prompt tells the PM to weigh analysts by the quality of their evidence, not by a simple vote, and that flat is allowed.
4. The risk manager sizes the trade and can veto it, but can't flip the direction.

Messages between agents are short structured text (numbers plus a summary of 50 to 70 words), which keeps the prompts small. Each case is one decision with no memory between weeks, so decisions can run in parallel and the backtest has no look-ahead through shared state.

### 2.3 Optimization

We tried three things to make the council cheaper or better:

- **Adaptive debate (efficiency).** If all three analysts agree on direction with average confidence of at least 0.6, skip the bull/bear debate and let the PM decide from the reports alone. Debating only when there's real disagreement saves calls. To evaluate this without extra runs, every case also gets a "no debate" PM call, so we can mix the two after the fact.
- **Track-record PM (effectiveness).** In the first version the PM had no idea which analysts were actually any good. In this version the PM prompt also shows each analyst's running hit rate over all *previous* weeks (for example "TREND: right 223/408 times (55%)"), and tells it to trust analysts in proportion to their record. The record for week t only uses outcomes known by week t, and it's hidden until an analyst has at least 12 scored calls. The analyst and debate outputs are reused from the cache, so this only costs a new PM call and a new risk call.
- **Cheaper aggregators.** We also replace the PM with a plain confidence-weighted vote of the analysts (3 calls, no PM, no debate) to see how much the LLM aggregation step adds.

### 2.4 Implementation details

- Data: daily closes from Yahoo Finance (yfinance) for 2018 to Nov 2026. All features for date t only use rows dated t or earlier. A unit test checks this by wrecking every row after t and confirming the features don't change.
- 69 decision weeks x 6 assets = 414 decisions in the test window.
- LLM backend: `claude -p` with no tools and no settings, `MAX_THINKING_TOKENS=0`. Every call is cached on disk by a hash of (model, system prompt, prompt, sample index), so the whole experiment is resumable and every ablation reuses the exact same agent outputs.
- Up to 6 decisions run at once. One full pass of the council (414 x 8 calls including the ablation PM) took about 30 minutes.
- Code is Python (pandas, numpy, matplotlib), about 800 lines plus 11 unit tests (no look-ahead in features and track records, output validation, portfolio math).
## 3. Evaluation setup

### 3.1 Dataset

- **Assets:** SPY, QQQ, IWM, TLT, GLD and BTC-USD (shown to the agents as Asset A to F with a one line asset class).
- **Test window:** every Friday from 2025-08-01 to 2026-11-20, so 69 weeks x 6 assets = **414 decisions**. This whole window is after Claude Haiku 4.5's training data, so the model can't know what happened.
- **Label:** the close-to-close return from that Friday to the next Friday. Over the window 53.4% of asset-weeks went up, so it was a mildly rising market.
- **Probe window:** 24 weeks in the first half of 2022 (144 decisions), which *is* inside the model's training data. This is only used to check for memorization.

### 3.2 Metrics

Each system gives a position in [-1, 1] for every case. We combine the 6 assets into an equal-weight book each week and charge 5 basis points per unit of position change.

- **Sharpe ratio** (annualized, weekly returns x sqrt(52)). This is the main metric because it rewards return per unit of risk.
- **Total return** and **max drawdown** (the worst peak-to-trough loss) of the book.
- **Hit rate:** the share of non-flat calls where the direction was right, with a one-sided binomial p-value against 50%.
- **Coverage:** how often the system takes a position at all.
- **Cost:** LLM calls, tokens and dollars per decision.
- **Significance:** a paired bootstrap over weeks (10,000 resamples) for the difference in Sharpe between two systems. We only call a difference real if the 95% interval doesn't include 0.

### 3.3 Baselines and ablations

| Group | System | LLM calls per decision |
|---|---|---|
| No LLM | Buy and hold; 12 week momentum (sign of 12 week return); SMA50/200 trend (sign of the cross) | 0 |
| Single LLM | Single agent: one Haiku call that sees *all* the data slices and outputs direction + size | 1 |
| Single LLM, compute matched | Single agent x5 self-consistency: 5 samples, majority vote on direction, average size | 5 |
| Council | Full council (Section 2) | 7 |
| Council + optimization | Track-record PM | 7 |
| Ablations | No risk manager; no debate; adaptive debate; analyst vote only (no PM); each analyst alone | 1 to 6 |

"Direction only" rows use the call at full size (+1 / -1 / 0) so that we can compare direction quality separately from sizing.

## 4. Results

### 4.1 Main results

| System | Calls | Total return | Sharpe | Max DD | Hit rate | p (hit > 50%) | Coverage |
|---|---|---|---|---|---|---|---|
| Buy and hold | 0 | +2.7% | 0.21 | -14.5% | 53.4% | 0.09 | 100% |
| 12 week momentum rule | 0 | +4.7% | 0.32 | -19.2% | 53.4% | 0.09 | 100% |
| SMA50/200 trend rule | 0 | +4.7% | 0.34 | -11.9% | 54.1% | 0.05 | 100% |
| **Single agent** | 1 | +5.7% | **0.87** | **-2.9%** | 55.5% | 0.045 | 61% |
| Single agent x5 self-consistency | 5 | +4.4% | 0.64 | -3.5% | 54.9% | 0.06 | 65% |
| **Full council** | 7 | +1.2% | 0.19 | -5.0% | 55.9% | 0.028 | 68% |
| **Council + track-record PM** | 7 | +2.8% | 0.43 | -3.4% | **56.0%** | **0.021** | 72% |

![Equity curves](figures/equity_curves.png)

**The honest headline: the council did not beat a single agent.** The single agent had the best Sharpe of the LLM systems (0.87) and the smallest drawdown. The full council got 0.19, which is about the same as buy and hold. The track-record version more than doubled that to 0.43 and had a smaller drawdown than the plain council, but it still trailed the single agent. Giving the single agent 5x the compute (self-consistency) didn't help it either (0.64).

The council *did* have the highest hit rates (55.9% and 56.0%), and those are the only ones below p = 0.03. So the council was right slightly more often, but it made less money. Section 4.3 explains why.

**None of the Sharpe differences are statistically significant:**

| Comparison | Sharpe diff | 95% CI |
|---|---|---|
| Council + track-record PM vs Full council | +0.23 | [-0.21, +0.77] |
| Council + track-record PM vs Single agent | -0.44 | [-1.98, +1.14] |
| Full council vs Single agent | -0.68 | [-2.19, +0.82] |
| Full council vs Single agent x5 | -0.45 | [-1.93, +1.03] |
| Full council vs Buy and hold | -0.01 | [-2.17, +1.97] |
| Council (no risk) vs Council (no debate), direction only | -0.12 | [-0.77, +0.46] |

69 weeks is just not enough data to separate systems whose Sharpe ratios differ by less than about 1.5. The track-record vs plain council comparison has the tightest interval because those two share the same analysts and debate, so most of the noise cancels out.

### 4.2 Ablations: what each agent contributes

![Sharpe of every system](figures/sharpe_bars.png)

| Ablation (direction only unless noted) | Sharpe | Max DD | Hit rate | What it tells us |
|---|---|---|---|---|
| Full council, sized | 0.19 | -5.0% | 55.9% | |
| Remove risk manager | 0.02 | -8.5% | 55.9% | Risk manager adds +0.17 Sharpe and cuts drawdown by 40% |
| Also remove debate | 0.14 | -8.9% | 54.6% | Debate improves hit rate (+1.3 pts) but Sharpe goes 0.14 to 0.02 |
| Adaptive debate | 0.02 | -8.5% | 55.9% | Exactly the same decisions with fewer calls |
| Analyst vote, no PM | -0.10 | -13.0% | 52.2% | The LLM PM is better than a vote |
| Trend analyst alone | 0.94 | -5.7% | 53.9% | The best single signal in the whole study |
| Mean-reversion analyst alone | -0.40 | -18.4% | 47.7% | Worse than a coin flip |
| Macro analyst alone | -0.16 | -13.5% | 53.6% | Right often, but wrong on the big weeks |

The roles don't all help equally:

- **Risk manager: clearly useful.** Same directions, but sizing cut the drawdown from -8.5% to -5.0% and raised Sharpe from 0.02 to 0.19. It almost never vetoed (1% of cases, none on a non-flat call). It did its job through sizing, with an average size of 0.46.
- **PM: useful for resolving disagreement.** The analysts disagreed on direction in 84% of cases. When they did, the PM's call was right 53.7% of the time (214 calls) against 50.1% for a confidence-weighted vote (347 calls). Flat is a real option for the PM, and the vote can't use it.
- **Debate: small but real when it matters.** The debate changed the PM's decision in 56 of 414 cases (13.5%). On those cases the post-debate call was right 56% of the time (32 non-flat calls) and the no-debate call only 42% (24 calls). That's in the right direction but a small sample.
- **Mean-reversion analyst: actively harmful.** It was right only 47% of the time. The plain PM still agreed with it on 48% of its non-flat calls.

### 4.3 Why the council lost to one agent: it was willing to short

This is the most interesting finding. When we split the calls by direction:

| | Long calls | Hit rate | Avg weekly P&L | Short calls | Hit rate | Avg weekly P&L | Flat |
|---|---|---|---|---|---|---|---|
| Full council | 202 | 58.4% | +0.16% | 79 | 49.4% | -0.29% | 32% |
| Council + track-record PM | 200 | 59.0% | +0.21% | 98 | 50.0% | -0.24% | 28% |
| Single agent | 254 | 55.5% | | **0** | | | 39% |

The single agent **never went short once**. It agreed with the trend analyst's direction 94% of the time, and the rest of the time it just stayed flat. In a market that rose 53% of weeks, that's close to an ideal strategy. The council's longs were actually *better* than the single agent's (58% vs 55.5% hit). But the council also took 79 to 98 short trades that lost money on average. Those shorts were pushed by exactly the parts we added for "diversity of opinion": a mean-reversion analyst calling tops and a bear researcher whose whole job is to argue for shorting. In this market, more opinions just meant more ways to be wrong.

### 4.4 Optimization results

- **Track-record PM:** Sharpe 0.19 to 0.43, drawdown -5.0% to -3.4%, hit rate 55.9% to 56.0%, profitable longs +0.16% to +0.21% a week. By the end the PM was seeing records like trend 55%, macro 54%, reversion 47%, and its rationales used them ("REVERSION's neutrality (53% record...) carries minimal weight"). But it only cut its agreement with the reversion analyst from 48% to 44%, and it actually went short *more* (98 vs 79). So the improvement came mostly from better longs, not from fixing the short bias. The gain isn't significant yet (CI [-0.21, +0.77]).
- **Adaptive debate:** the analysts reached consensus in 13% of cases (55 of 414). In all 55, the PM made the same call with or without the debate, so skipping it there loses nothing and saves 2 calls each time. That's 6.73 calls per decision instead of 7 (about a 4% saving) with identical results. It's a free win, but a small one, because the analysts almost never fully agreed.

### 4.5 Cost

| System | Calls | Input tokens | Output tokens | API-equivalent cost per decision |
|---|---|---|---|---|
| Single agent | 1 | 1,188 | 125 | $0.0018 |
| Single agent x5 | 5 | 6,033 | 627 | $0.0092 |
| Full council | 7 | 4,817 | 765 | $0.0086 |

The council costs about 4.8x a single agent per decision, which is about the same as 5-sample self-consistency. The whole project (about 6,500 calls including ablations and the probe) would be roughly $10 at API prices. We ran it through a Claude subscription instead.

### 4.6 Memorization probe

On the 2022 window (inside the model's training data), the single agent with **real tickers and dates** had a 44.7% hit rate, against 40.0% with anonymized prompts. Both were mostly flat (26 to 28% coverage) and both lost money during the 2022 sell-off. With only about 40 non-flat calls each, the 4.7 point gap is not significant, so we didn't find clear evidence that the model can recall weekly price moves. That's reassuring for the anonymized design, but it doesn't prove there's no leakage. It's the reason we keep the main results on the post-cutoff window anyway.

### 4.7 Per asset

![Hit rate per asset](figures/per_asset_hit.png)

All three LLM systems did best on gold (63 to 68%) and the equity funds (56 to 61%), which trended up for most of the window. All three were below 50% on long bonds (TLT) and bitcoin, which were the choppy assets. The council was a little better than the single agent on TLT (49% vs 40%) and worse on bitcoin (41% vs 45%).

## 5. Lessons and experience

1. **More agents isn't automatically better, and our results show it.** We expected specialization plus debate to win. In this market it didn't. A single model that sees everything ended up following trend and staying flat, which beat a team that heard more opinions. The value of a multi-agent setup depends on whether the extra voices are actually right. Our mean-reversion analyst was wrong more than half the time, and the system had no built-in way to know that.
2. **The ablations taught us more than the headline numbers.** If we'd only compared "council vs single agent" we would have concluded "council bad." Breaking it down showed that the risk manager and the PM's disagreement handling both help, the debate helps a little when it changes the call, and the real damage comes from one analyst and the short bias. That's an actionable result: drop or downweight that analyst, or let the PM go flat instead of short when the trend analyst disagrees.
3. **Agents need feedback on who is right.** A real trading desk learns which analysts to trust. Our first council had no memory, so it treated a 47% analyst like a 55% one. Adding a track record was the single most effective change (Sharpe more than doubled). The next step would be stronger feedback, like making each analyst's weight explicit or letting analysts see their own record.
4. **Role prompts create biases.** The bear researcher has to argue for shorting even in a bull market, and the PM can't tell a strong argument from a well-written one. Both researchers rated themselves at almost exactly 0.53 strength on average, so the "strength" number carried basically no information. A future version should score the debate against evidence rather than trust self-ratings.
5. **Statistics matter more than the backtest chart.** Our equity curves look different, but the bootstrap says almost none of the differences are significant with 69 weeks. With trading data it's very easy to fool yourself, especially when testing 17 systems at once (the uncorrected p-values on hit rate are optimistic for that reason).
6. **Look-ahead is the biggest trap with LLMs and finance.** The model has read the news. We spent real time on this: a post-cutoff test window, hiding names and dates, giving macro levels as percentiles so dates can't be inferred, unit tests that wreck future data to prove the features ignore it, and the 2022 probe. Without this, any LLM trading result would be unreliable.
7. **Engineering lessons.** (a) The Claude CLI turns on extended thinking by default. That made each call use about 3,000 hidden tokens and take 25 seconds. Turning it off made the whole experiment 15x faster with the same output format. (b) We hit a usage limit and the laptop went to sleep mid-run. Caching every call on disk meant both times we just reran the script and it continued where it stopped. (c) Caching also made ablations almost free, since they reuse the exact same agent outputs.
8. **LLM agents still make things up.** In the demo transcript the bull researcher said bitcoin was "+10.7% YTD" when that number was actually its 26 week return. Small, but in a real system those errors pass from agent to agent.

## 6. Limitations and future work

- One test window of 69 weeks in a mostly rising market. A sideways or falling market could reverse the long-vs-short story. More assets or daily decisions would give more statistical power.
- One model (Haiku 4.5) for every role. A mixed team, like a stronger model for the PM only, might change the results.
- One round of debate and no memory across weeks except the track record. Multi-round debate, or letting the risk manager see the book's recent P&L, are natural next steps.
- No news or fundamentals, only price-derived data, because historical news is hard to get without leakage.

## Appendix: how to run

```
python run_experiments.py              # council + single agent x5 on the test window
python run_experiments.py --track      # track-record PM optimization
python run_experiments.py --probe      # memorization probe (2022)
python analyze.py                      # every table and figure in this report
python demo.py SPY                     # live demo of the council for this week
```
