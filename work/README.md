# Progress log — FlyRank ML track

A short record of each assignment: what I built, what the numbers were, and what I decided. My own words come from my notebooks; the receipts are copied from the notebook outputs.

## Decisions log

- **Lane (decided 24 Nov 2026):** freestyle direction Growth / Recovery / Momentum Prediction, in a staged form with ideas from a seasonality-aware refresh queue built in. I started with Lane 2 (Refresh / Content Opportunity Scoring) as a provisional choice, and I also looked at AI Referral Opportunity. I chose this direction because it turns my own observations (the wait before judging an article, and seasonality) into design features, it gives a forecast from prior and future windows instead of an association check, and it can grow as months of data are added.
- **Frozen baseline (ML-07, Lane 2 on the starter data):** the STALE_VISIBLE refresh rule. Precision@10 / @20 / @50 = 0.600 / 0.450 / 0.440 against a base rate of 0.542. It stays as my submitted record. I still need to build a new baseline for the freestyle lane, and to check how the track treats the lane switch for Week 5, which asks for the same pages as the Week 4 baseline.
- **Freestyle baseline v1 (frozen 24 Nov 2026):** flag a page if its impressions in the last 14 days of the prior window fell by 20% or more compared with the 14 days before. Settings: at least 100 impressions in the earlier 14 days; rank by size of fall, then by prior daily impressions; held-out clients chosen by `GroupShuffleSplit` (20% of clients, seed 42); prior window February 2026, future window March 2026; label = future daily impressions below 80% of the prior daily average. These settings are not edited after the run. Any change becomes a new version in the build log.
- **Validation:** hold out whole clients, not random pages. The ML-01 held-out comparison used a random page split, so a client-level test is still to do.
- **Data conventions:** rate columns are percentages (ctr 0.76 means 0.76%); `avg_position = 0` means no data; `trend_direction` and `trend_pct` are never features (they make the label).
- **Working note on timing:** articles usually get a few months after their initial post or refresh before their trend is judged, because of Google search algorithm updates. I plan to keep this waiting period configurable by action.

---

## ML-01 — Run the Starter Notebooks

- **Notebooks:** `notebooks/01_first_look_and_discovery.ipynb`, `notebooks/02_your_first_readable_model.ipynb` (committed 29 Oct 2026).
- **Receipts, notebook 01:** hand-written rule Precision@50 0.240 (about 12 of the top 50) vs random forest 0.740 (about 37 of the top 50), roughly 3.1x. Top-50 declining rate on the full data 0.340.
- **My discovery (notebook 01):** This analysis found essentially no linear relationship (correlation = 0.001) between keyword search volume and page impressions. Filtering out zero-impression pages made no difference, as all 30,000 pages in the sample had at least one impression. In this sample, search volume does not appear to track the impressions a page gets. These findings are observed and directional, based on a single anonymized dataset, and should not be generalized to Google’s algorithms or broader search behavior.
- **Receipts, notebook 02:** hand rule Precision@20 0.900 and @50 0.680; depth-2 tree 0.550 and 0.600; leaky tree 1.000. Depth-4 tree 0.680; swapped features 0.720 (first split `avg_position`). On a held-out split, the rule and both depth-4 trees all scored 0.660; the rule flagged only 17 of 30,000 pages (4 in the test set).
- **My experiment (notebook 02):** This analysis compared a hand-written rule with decision trees for finding declining web pages. The hand rule, while precise for the 17 of 30,000 pages it flagged, left most pages unranked and guessed for the rest. Decision trees ranked every page, and a deeper tree improved Precision@50 in-sample (from 0.600 to 0.680).

After swapping impressions_90d for engagement_rate, the first split became avg_position. On held-out pages, however, the rule and both depth-4 trees scored 0.660, so the swapped features’ in-sample edge (0.720) disappeared. With only 50 pages and a single split, small differences may simply be noise. The key lesson is to evaluate results honestly and state clearly what my experiment actually demonstrates.

## Week 1 — Research question (`work/notebooks/w01_research_question.ipynb`)

**My lane and why**

I am choosing Lane 2, Refresh / Content Opportunity Scoring. It builds on the hand rule and model comparison I already ran in notebooks 01 and 02, and its output (a ranked review queue) is something an editor can act on directly. This is a provisional choice. By Week 4 I will compare it with the AI Referral freestyle direction, which connects to my interest in generative-engine optimization.

**The question**

Unit of analysis: one page. Output: a ranked list of pages with a short reason for each.
Action: the editor reviews the top pages and decides whether to refresh, leave or monitor each one.
Cost of a wrong call: if the ranking is wrong, editor hours go to pages that did not need work, or a page that keeps losing visibility is missed.
Why data or ML can help, and why it is not just “train a model”: no person can read 30,000 pages, and a simple rule flags only 17 of them. A ranking can cover every page, but it must be judged against that rule and checked on pages it has not seen.

**The data**

In the starter dataset, there are 30,000 pages across 32 clients. 54.2% of pages are marked as declining, which is more than an editor can review. A simple stale-and-visible rule (180+ days since update and 500+ impressions) flags only 17 pages, so most pages go unranked. In notebook 01, a learned model scored 0.740 on Precision@50 against 0.240 for a hand rule, in one run.

**Careful words**

I can say: which signals are observed more often among declining pages in this sample, and that a ranking can help editors prioritize. These are directional, decision-support findings.
I cannot say: that a refresh will cause recovery, how Google’s algorithm works, or anything about AI citations or AI visibility. The “declining” label is a proxy based on recent data, not a confirmed future outcome. I will keep client data out of anything public.

## ML-03 — Frame Your Lane as an ML Task (`work/notebooks/w02_ml_task_framing.ipynb`, committed 10 Nov 2026)

**Task type**

The main goal is to produce a ranked list of pages so editors know which ones to review first. Even though the model is trained using a yes/no label for whether a page is declining, the output is an ordered list that prioritizes editorial attention. For every page that ranks near the top, the editor chooses whether to update, add new content, safeguard, remove unnecessary material, or simply keep an eye on it.

**Target or proxy**

The model uses the is_declining_label, which is created from trend_direction == “down”—this is based on the percentage change in performance in the current window. Because the label comes from the outcome variable (trend_direction and trend_pct), these cannot be used as features to avoid leakage. The label is only a proxy for actual decline and may not be perfect.

**Success metric**

“Good” means the model achieves a higher Precision@50 (the fraction of the top 50 pages labelled as declining) than both the base rate (54.2% of all pages) and the stale (180+ days) and visible (500+ impressions) rule, measured on clients the model has not seen before (not just new pages from a client already in the dataset).

**Unit of analysis**

Each of the initial rows represents a single page, and pages from the same client can appear multiple times. This is why I plan to validate performance using entire clients. The target variable, is_declining_label, is set to 1 when the trend_direction is “down.”

**Why ML**

It’s challenging to combine factors like age, impressions, position, and CTR in a single rule, since setting all the cutoffs and weights by hand is both subjective and limiting. Using a model allows these signals to be integrated, providing a ranking for every page without manual thresholds. However, there’s not yet clear evidence that the model outperforms the rule. In notebook 02, both the rule and the tree-based model achieved a Precision@50 of 0.660 using a random split at the page level. That result is based on just one split, and in the test set, the rule only gave non-zero scores to four pages—meaning most of its top 50 were ties at zero. I still need to evaluate performance using a client-level split for a more robust comparison.

## ML-04 — Search Intelligence Data Contract (`work/notebooks/w03_data_contract.ipynb`, committed 15 Nov 2026)

**Data source, unit, window, exclusion, and validation**

- Each row in the daily table `fact_content_daily_performance` (March 2026 partition) represents one page for one client on one day. Query 1 confirmed there are no duplicate (client, page, date) keys.
- For modeling, my unit is a single page, aggregating its daily rows (summing impressions and clicks, averaging position).
- Analysis window: March 1–31, 2026. The "decision moment" is March 15: features use data from March 1–15, and outcomes are measured from March 16–31. June 2026 is kept aside as a sealed test month.
- The proxy for ranking is whether a page's daily impressions drop in the outcome window (see label below).
- Exclusion: I exclude any page with fewer than 100 impressions in March 1–15, since there isn't enough data for a trend.
- Since pages from the same client aren't independent, model validation holds out whole clients, not just random pages.

**Label, features, context, and exclusions**

**Label:** `declined` = 1 if a page's average daily impressions in March 16–31 are below 80% of its average in March 1–15. This is only a proxy for real decline, and using two short windows adds noise. No column from the outcome window (March 16–31) is allowed as a feature.

**Features (all from March 1–15, knowable at the decision moment):**

- `impr_early`: sums impressions only up to March 15
- `clicks_early`: sums clicks only up to March 15
- `ctr_early`: divides those two early totals
- `pos_early`: averages daily position on days with a recorded position up to March 15
- `active_days_early`: counts days with impressions up to March 15

**Context columns:**

- `client_hash_id`
- `content_hash_id`
- `report_date`

**Excluded columns and rationale:**

- Late-window impressions (these form the outcome and would leak the label)
- `sessions_ai` and `ai_*` columns (sparse across the warehouse per the data guide; I did not check March separately, and they belong to a different modeling lane)

**Data completeness, analytics, and NULL handling**

- Of the 9.84 million daily rows (55 clients, 331,437 pages), about 37% have search data and about 4% have analytics data. AI-referral columns are session counts that probably depend on analytics, but this still needs confirmation.
- The analytics flag can be TRUE, FALSE, or NULL. Filtering with `IS TRUE` counts only explicit TRUE values, so NULL rows are intentionally treated as "not available."

**Features: knowable at the decision moment because:**

- `impr_early`: sums impressions only up to March 15
- `clicks_early`: sums clicks only up to March 15
- `ctr_early`: divides those two early totals
- `pos_early`: averages daily position on days with a recorded position up to March 15
- `active_days_early`: counts days with impressions up to March 15

**Results note**

On one slice (March 2026, 55 clients), the honest quick score on held-out clients was AUC = 0.538 and Precision@50 = 0.100 in this saved run, against a base rate of 0.181, so not better than chance on this split. Precision@50 is fragile here: the small tree gives only a few distinct scores, so the top 50 is mostly ties, and an earlier run of the same code gave 0.160. Adding a column from the outcome window raised Precision@50 to 1.000 (AUC 0.831), showing how leakage inflates a score. I removed it and kept the honest number. This is a directional result from one split; I haven't tested other time windows or longer histories yet.

**Named limitation**

Only about 37% of March's daily rows include search data and about 4% have analytics data, so this analysis covers a minority of rows.

- **Receipts (March 2026 slice):** 9,841,378 daily rows, 55 clients, 331,437 pages, 31 days (2026-03-01 to 2026-03-31); no duplicate keys. Search data on 3,611,061 rows, analytics data on 413,966, both on 364,347; 3,018,741 rows with a NULL analytics flag. 176,738 pages with search data, 77,540 kept after the volume floor, 32.8% declined. Honest quick score on held-out clients: Precision@50 0.100, AUC 0.538, base rate 0.181; with the deliberate leak: Precision@50 1.000, AUC 0.831.

## ML-07 — Baseline Action Score and Top-20 Review (`work/notebooks/w04_baseline_score.ipynb`, committed 19 Nov 2026)

A page should be considered for a refresh review if it gets a solid number of views, isn't brand new, and hasn't been updated for quite a while. Pages that are both highly visible and more out-of-date get higher priority for review.

**My rule**

The rule uses only three inputs: impressions in the last 90 days, days since the last update, and total content age. For each page, the rule calculates a score as:

score = impressions_90d × staleness_weight

where staleness_weight = days_since_last_update (capped at 180) / 180.

- **Eligibility:** at least 500 impressions in the last 90 days, at least 90 days since the last update, and content at least 90 days old. I chose these thresholds to focus on established, visible pages that might benefit most from a refresh, and to avoid noise from recent or little-seen content.
- **Reason code:** STALE_VISIBLE
- **Action:** refresh review

The label indicating whether a page is declining is used only in signal checks and evaluation, not as an input to the ranking.

**Signal check 1: staleness** (the signal behind FlyRank's refresh flags)

- **Belief:** Pages left untouched for longer are more likely to see declines.
- **What the table shows:** Declining rate is 51.1% (0–30 days since update, n=20,480), 58.9% (31–90 days, n=175), 61.1% (91–180 days, n=9,171), and 47.1% (181+ days, n=174).
- **Verdict: MIXED.** The declining rate rises with staleness up to 180 days, but then drops in the oldest group, which has few pages and may not be reliable.
- **Extra note:** Days since update takes only a handful of values: 20 and 104 days account for most pages (68%). The 104-day group covers 8,773 pages, making up almost all of the 91–180 group. This pattern is consistent with a site-wide update or sync across many pages.

**Signal check 2: volume**

- **Belief:** More visible pages are at greater risk of decline, so higher volume should correlate with a higher declining rate.
- **What the table shows:** Declining rate is 38.9% (1–100 impressions, n=8,006), 60.4% (101–500, n=5,279), 62.1% (501–3,000, n=8,432), and 57.0% (3,000+, n=8,283). Among the largest pages: 60.6% (3k–10k), 55.0% (10k–30k), 46.2% (30k+).
- **Verdict: MIXED.** The declining rate increases with volume at the low end but falls off among the biggest pages, suggesting that extremely high volume may be linked to greater stability.

The rule ranks 6,575 of 30,000 pages (21.9%) and writes the ranked queue to work/outputs/baseline_action_score.csv.

**Weak picks**

- **Weak pick 1:** The top 20 are all extremely large pages (176,000+ impressions), yet pages in the 30k+ group have the lowest declining rate (46.2%), below the base rate of 54.2%.
- **Weak pick 2:** Rank 10 has over 200,000 impressions but a CTR of 0.00, which may be a tracking error.
- **What it means for the baseline:** Precision@10 is 0.600, @20 is 0.450 and @50 is 0.440, against a base rate of 0.542. Overall that is no better than random picking, and below it at 20 and 50. This is the baseline the Week 5 model has to beat.

**Leakage check**

- **Inputs used:** impressions_90d, days_since_last_update, content_age_days. Not used: trend_direction, trend_pct, any product flags.
- **Caveat:** The starter data is a single snapshot, and impressions_90d covers the same 90 days as the label (last 30 vs previous 30), so this is an association check, not a forecast.

- **Receipts:** base rate 54.2%. Staleness buckets declining rate: 51.1% (0–30 days, n=20,480), 58.9% (31–90, n=175), 61.1% (91–180, n=9,171), 47.1% (181+, n=174). Volume buckets: 38.9% (1–100, n=8,006), 60.4% (101–500, n=5,279), 62.1% (501–3,000, n=8,432), 57.0% (3,000+, n=8,283). Queue: 6,575 of 30,000 pages. Precision@10 / @20 / @50 = 0.600 / 0.450 / 0.440 vs base rate 0.542. The full top-20 review is in the notebook. Metrics file: `work/outputs/baseline_metrics.json`.

## Freestyle plan

**My direction:**
I chose the Growth / Recovery / Momentum Prediction direction and will start with decline prediction, because understanding which pages are at risk of losing visibility is a practical way to help editors focus their efforts. Growth and recovery can follow once the decline patterns are clear.

**My question:**
I want to find out which pages are likely to lose visibility in the next window, so editors know which ones to prioritize for review.

**Data and windows:**
I will use the warehouse daily table, building features from an earlier time frame and measuring outcomes in a later window. The windows are set by month, and I compare each page with its own client. Because history depth differs by client, I will check each client's data start before using it, and I may move to per-client windows later. I'll keep June 2026 sealed as a test period to assess generalization.

**The label:**
A page is labeled as declining if its future daily impressions fall below 80% of its prior daily average. I will only include pages that have enough impressions in the prior window (I started with 100) and confirmed search data, making sure not to use any feature from the outcome window.

**Seasonality and timing:**
To avoid mistaking seasonal shifts or algorithm changes for real decline, I will compare each page's trend with its client's typical patterns and, where history exists, with the same period last year. I'll also require a minimum "maturity window" before judging a page, with the length depending on the action type.

**Baseline and test:**
My baseline is a simple rule: I will flag a page as likely to decline if its impressions in the last 14 days fell compared with the 14 days before, by an amount I will choose and write down. I'll score this using Precision@K against the base rate and always test on whole clients that the model has not seen.

**Limits and next steps:**
The main risks are that the signal could be weak (as in ML-04, where the honest score was close to the base rate) and that seasonality or short windows might add noise. First, I'll check more month pairs and run a spike test, then benchmark the baseline.

## Freestyle build log — versions and adjustments

Every version records its settings, its results, and what I changed and why. A version is never edited after it has been run. A change becomes a new version, with one change at a time and the reason written before I run it. Version 1 is always reported next to later versions. The sealed month (June 2026) is never used while developing.

### Version 1 — prior-window baseline, February to March 2026 (frozen)

Run in my scratch notebook `work/notebooks/freestyle_windows.ipynb` on 24 Nov 2026. The baseline cells were saved to GitHub on 25 Nov 2026 (commit 1666e5d), together with the grouped-fold check.

**The rule:** flag a page as likely to decline if its impressions in the last 14 days of the prior window fell by 20% or more compared with the 14 days before.

| Setting | Value | Why |
|---|---|---|
| Drop threshold | 20% | Mirrors the 80% line in the label; chosen before looking at results |
| Minimum earlier impressions | 100 in the earlier 14 days | Small numbers create fake falls |
| Pages with no search data in the last 14 days | left out | Unknown is not the same as zero |
| Ranking | size of fall, then prior daily impressions | A written tie policy |
| Test clients | 20% of clients held out whole, seed 42 | A client's pages never in both groups |
| Windows | prior = Feb 2026, future = Mar 2026 | June 2026 stays sealed |

**Results**

| | All judgeable pages | Held-out clients |
|---|---|---|
| Pages / clients | 57,841 / 27 | 958 / 6 |
| Base rate (share that declined) | 0.287 | 0.356 |
| Flagged | 12,838 | 384 |
| Precision of flagged pages | 0.546 | 0.536 |
| Precision@50 / @100 / @500 | 0.94 / 0.92 / 0.888 | 1.00 / 0.92 / 0.474 |

Of the 80,322 pages in the window, 70,927 had both 14-day numbers.

**What I observed** _(draft wording, to confirm)_
- The rule works at the top of the list: in the held-out clients 50 of the top 50 declined, against a base rate of 0.356.
- It weakens further down: Precision@500 is 0.474 in the held-out clients, still above the 0.356 base rate but much lower than across all pages (0.888).
- The held-out view is thin (6 clients, 958 pages, one split, one month pair), so these numbers are directional.
- Part of the result may be persistence: a page whose recent level is below its earlier level is already under the prior average, so if the recent level continues, the label is met. This is not leakage, since the rule uses only prior-window data, but it means the result is not a deep prediction.
- The ten highest-ranked pages that did not decline were small pages (112 to 528 impressions in the earlier 14 days) with large relative drops, from about two clients, and several rebounded. Ranking by relative fall alone puts noisy small pages first.

#### Version 1 — grouped-fold check (rule unchanged)

Run on 25 Nov 2026 with `GroupKFold` (5 folds, every client held out once). Each fold is scored against its own base rate.

| Fold | Pages | Clients | Base rate | Flagged precision | Lift | Precision@50 | Precision@100 | Precision@500 |
|---|---|---|---|---|---|---|---|---|
| 1 | 14,787 | 1 | 0.261 | 0.385 | 1.48 | 0.78 | 0.79 | 0.576 |
| 2 | 12,756 | 1 | 0.300 | 0.465 | 1.55 | 1.00 | 0.97 | 0.784 |
| 3 | 10,099 | 7 | 0.238 | 0.562 | 2.36 | 0.96 | 0.94 | 0.756 |
| 4 | 10,100 | 7 | 0.432 | 0.853 | 1.97 | 0.96 | 0.98 | 0.976 |
| 5 | 10,099 | 11 | 0.212 | 0.371 | 1.75 | 0.68 | 0.63 | 0.462 |
| Mean (unweighted) | 11,568 | 5.4 | 0.289 | 0.527 | 1.82 | 0.876 | 0.862 | 0.711 |

**What I observed** _(draft wording, to confirm)_
- In every fold the flagged pages declined more often than the base rate: the lift ranged from 1.48 to 2.36.
- The top-of-list precision varied a lot by fold (Precision@50 from 0.68 to 1.00; Precision@500 from 0.462 to 0.976), so the single split of 6 clients in the first run was a noisy guide.
- Two of the five folds are one client each, and the base rate ranges from 0.212 to 0.432, so the client mix strongly affects the numbers. This is a check across clients, but not across many independent clients.
- This is still one month pair (February to March 2026).

#### Version comparison on the same five client folds (rule versions and a no-rule floor)

Run on 25 Nov 2026. Each version is scored on the same five client folds as the grouped-fold check. Lift is precision divided by that version's own base rate (above 1 beats chance).

| Version | Base rate | Lift of flagged pages | Lift @50 | Lift @100 | Lift @500 | Worst fold @500 |
|---|---|---|---|---|---|---|
| v1 (frozen) | 0.29 | 1.82 | 3.16 | 3.09 | 2.49 | 2.18 |
| v2 rank by stake | 0.29 | 1.82 | 2.02 | 1.92 | 1.79 | 1.53 |
| v3 minimum 300 impressions | 0.26 | 2.04 | 3.50 | 3.28 | 2.60 | 2.33 |
| No rule: rank by prior impressions | 0.29 | n/a | 1.13 | 1.11 | 0.91 | 0.59 |

Lift @500, fold by fold:

| Version | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| v1 (frozen) | 2.21 | 2.61 | 3.17 | 2.26 | 2.18 |
| v2 rank by stake | 1.69 | 1.53 | 2.47 | 1.54 | 1.72 |
| v3 minimum 300 impressions | 2.33 | 2.39 | 3.28 | 2.48 | 2.50 |
| No rule: rank by prior impressions | 1.20 | 0.92 | 0.59 | 0.83 | 1.01 |

**What I observed** _(draft wording, to confirm)_
- Ranking by prior impressions alone is about chance (lift 0.91 at 500) and below chance in 3 of 5 folds, so the rule adds signal beyond "big pages first."
- Ranking by stake (v2) was worse than v1 in all five folds. It puts big pages first, and big pages behave like the no-rule floor. It optimizes for impact, not for the chance that a page declines, so it should be judged with a value measure (impressions lost in the top K) and not with precision.
- Raising the minimum to 300 impressions (v3) was better than v1 in 4 of 5 folds (mean lift @500 2.60 against 2.49) and worse in fold 2 (2.39 against 2.61). The gain is small and not uniform, and v3 judges 37,516 pages against 57,841 for v1 (64.9%), so it covers a third fewer pages.
- Version 1 stays frozen as the bar a model must beat. These are results from one month pair, with two single-client folds, and are directional.

### Adjustment log

Each row is a separate version or check. Results are filled in after the run.

| Version | What changes (one thing at a time) | Why | Status | Result |
|---|---|---|---|---|
| v1 | Baseline as above | The bar a model has to beat | Run, frozen | See above |
| v1 folds | Evaluate v1 on every client fold (rule unchanged) | A single split of 6 clients is thin; report every fold | Run | 5 client folds: flagged precision 0.371 to 0.853 (mean 0.527) against base rates 0.212 to 0.432 (mean 0.289), a lift of 1.48 to 2.36 (mean 1.82). Precision@50 0.68 to 1.00 (mean 0.876); Precision@500 0.462 to 0.976 (mean 0.711). Two of the five folds are a single client. |
| v2 | Rank by stake (fall × prior daily impressions) instead of relative fall | False alarms were small noisy pages; the Week 4 lecture says rank by what is at stake | Run | Worse than v1 in all 5 folds: mean lift @500 1.79 against 2.49 (worst fold 1.53). It puts big pages first, which behave like the no-rule floor. Needs a value measure, not precision. |
| v3 | Raise the minimum earlier impressions from 100 to 300 | Reduce noise from small numbers | Run | Better than v1 in 4 of 5 folds: mean lift @500 2.60 against 2.49, lift @50 3.50 against 3.16; worse in fold 2 (2.39 against 2.61). Judges 37,516 pages, 64.9% of the 57,841 that v1 judges. |
| no rule | Rank by prior impressions alone (no flag) | The floor: what an editor might do with no rule | Run | Lift @50 1.13, @100 1.11, @500 0.91 (worst fold 0.59); about chance, below chance at 500 in 3 of 5 folds. |
| v4 | Run v1 on March to April | Check whether the result holds on another month pair | Planned | — |
| v5 | Spike check on the prior window | A fading spike can look like a decline | Planned | — |
| v6 | Stricter label: future compared with the recent level | Test whether the result is only persistence | Planned | — |

---

## Exploration, not submitted — freestyle windows

A scratch notebook for the Growth / Recovery / Momentum direction I chose (`work/notebooks/freestyle_windows.ipynb`, first committed on 23 Nov 2026, not submitted on a card): features from a prior window, outcome in a future window, declined = future daily impressions below 80% of prior, compared with the page's client. February to March 2026: 80,322 eligible pages across 37 clients, 26.7% declined. Of the 21,482 declined pages, 17,837 fell while their client's typical page held steady, 3,609 fell with a client-wide dip, and 36 had an unknown client. A check on the same transition a year earlier found almost no sign of a repeated dip, with last-year information for only 20,511 pages.

**What this suggests**

On the February to March 2026 slice, 17,837 of the 21,482 declined pages fell while their client's typical page did not fall by 10% or more, and 3,609 declined along with a client-wide dip (36 had no reliable client comparison). This suggests that most page-level declines may be specific to the page, possibly because of content issues or competition, or because they are only temporary fluctuations such as a fading spike, while a smaller share could be due to broader, possibly seasonal or market factors affecting the whole client. If I were the editor, I would review the pages that declined while their client held steady first, since these are more likely to be page-specific and a targeted review seems the better use of limited time. The pages that declined along with their client's dip I would monitor or revisit later, as their trend may reflect factors a page edit cannot change. I can't say whether these results hold for other time periods. The same-period check from a year earlier covered only about a quarter of the pages (20,511), so it does not settle whether the client-wide dips are seasonal.

**What I will test next**

Next, I will compare additional month pairs, such as March to April and April to May, to see whether the client-wide dips stay near 17% of declined pages or change over time. Then I will check for spikes by looking at whether a page's peak day in the earlier window explains some of the sharpest drops, meaning the decline may just be a fading spike and not a true loss. Finally, I will evaluate a simple recent-trend rule as a baseline, scoring it by Precision@K against the base rate on held-out clients.
