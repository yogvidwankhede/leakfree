# Measuring feature leakage, one mistake at a time

## Summary
All numbers below are in the tables of this report, from the committed `results/`.

- The mistake matters more than the fact of leaking. On the same features, inflation in AUC
  ranges from under 0.001 (a smoothing prior fitted on all labels) to about 0.5 (leave-one-out over
  the whole table, which lets the model recover the label exactly).
- Offline results can also move the other way. A training-period snapshot scores *worse* offline
  than the same model does with fresh features, and a same-day join that drops the own row leaves
  boosted trees poor offline and poorer still in production.
- Gaps with no look-ahead at all (daily refresh, one day of label delay) inflate AUC by about
  0.03 to 0.04. Retraining on the stale values recovers little of the production loss, so most of
  it is lost information rather than training skew.
- A perturbation detector flagged 13 of 14 planted leaks and none of 7 correct features. The one
  miss is structural: a table computed outside the function it is given.
- Resampling rows, as an earlier version did, gave intervals roughly a third as wide as resampling
  users.

## Question
Aggregate features ("this movie's share of good ratings so far") are easy to compute wrongly in
a batch job. How much does each specific mistake change offline results, what does the model
lose in production, and can the mistakes be caught mechanically?

## Setup
**Task.** MovieLens-1M (Harper and Konstan, 2015): predict `rating >= 4` for a (user, movie,
time) triple. The split is at a point in time, with no timestamp on both sides.
<!-- results:split_sizes -->
800,164 training rows, 200,045 test rows from 1,783 users, 1,000 bootstrap draws.
<!-- /results:split_sizes -->

**Features.** Seven families declared in [`leakfree/catalog.py`](leakfree/catalog.py): history
volume, all-time rates, time windows, recency and age, exponential decay, last-n sequences, and
crosses (user by genre, movie by user segment), plus three static attributes.

**Correct rule.** A read at time t sees events with `ts < t`. Ratings that share a second never
see each other. Smoothing priors are the constant 0.5, not a number fitted on data.

**Models.** Standardised logistic regression, and scikit-learn's histogram gradient boosting
with 200 iterations and no early stopping.

**Three numbers per scenario**, all on the same test rows:

- *offline*: trained and evaluated on the scenario's features, which is what would be reported;
- *production*: that same model, fed what production can actually compute;
- *trained correctly*: trained and evaluated on the production features.

*Inflation* is offline minus production. *Cost* is trained-correctly minus production.

**Intervals.** Percentile bootstrap that resamples test **users** with replacement, paired
across the models being compared. Rows from one user are not independent.

## Leakage, one kind at a time

| Scenario | What the training code does |
|---|---|
| `own_row_and_ties` | history includes `ts <= t`: the row's own label and same-second rows |
| `ties_only` | own row excluded, other same-second rows included |
| `same_day` | a daily partition is joined on the same day |
| `same_day_no_self` | the same, with the own row removed |
| `full_table` | one aggregate over the whole table |
| `leave_one_out` | whole table except the row itself |
| `train_snapshot` | one table built from the training period, joined to every row |
| `fitted_prior` | correct history, but the smoothing prior is the mean of all labels |

<!-- results:leaks -->
| Scenario | Model | Offline AUC | Production AUC | Trained correctly | Inflation (95% CI) | Cost in production (95% CI) |
|---|---|---|---|---|---|---|
| `own_row_and_ties` | Logistic | 0.8836 | 0.7182 | 0.7951 | +0.1654 [+0.1593, +0.1714] | +0.0769 [+0.0718, +0.0826] |
| `own_row_and_ties` | Boosted trees | 0.9398 | 0.7337 | 0.7938 | +0.2061 [+0.1991, +0.2129] | +0.0601 [+0.0570, +0.0633] |
| `ties_only` | Logistic | 0.8005 | 0.7950 | 0.7951 | +0.0055 [+0.0049, +0.0062] | +0.0001 [-0.0003, +0.0004] |
| `ties_only` | Boosted trees | 0.7961 | 0.7906 | 0.7938 | +0.0055 [+0.0047, +0.0065] | +0.0033 [+0.0022, +0.0044] |
| `same_day` | Logistic | 0.8257 | 0.7206 | 0.7951 | +0.1051 [+0.1001, +0.1104] | +0.0745 [+0.0681, +0.0813] |
| `same_day` | Boosted trees | 0.8923 | 0.7538 | 0.7938 | +0.1385 [+0.1322, +0.1450] | +0.0400 [+0.0371, +0.0430] |
| `same_day_no_self` | Logistic | 0.7994 | 0.7886 | 0.7951 | +0.0109 [+0.0099, +0.0119] | +0.0065 [+0.0055, +0.0075] |
| `same_day_no_self` | Boosted trees | 0.6688 | 0.6487 | 0.7938 | +0.0202 [+0.0123, +0.0283] | +0.1452 [+0.1347, +0.1545] |
| `full_table` | Logistic | 0.8332 | 0.7429 | 0.7951 | +0.0903 [+0.0861, +0.0944] | +0.0521 [+0.0484, +0.0563] |
| `full_table` | Boosted trees | 0.8421 | 0.7726 | 0.7938 | +0.0696 [+0.0661, +0.0730] | +0.0213 [+0.0192, +0.0233] |
| `leave_one_out` | Logistic | 1.0000 | 0.5001 | 0.7951 | +0.4999 [+0.4986, +0.5010] | +0.2949 [+0.2878, +0.3024] |
| `leave_one_out` | Boosted trees | 1.0000 | 0.5188 | 0.7938 | +0.4812 [+0.4783, +0.4841] | +0.2750 [+0.2679, +0.2820] |
| `train_snapshot` | Logistic | 0.6211 | 0.7360 | 0.7951 | -0.1150 [-0.1247, -0.1050] | +0.0591 [+0.0550, +0.0634] |
| `train_snapshot` | Boosted trees | 0.7201 | 0.7731 | 0.7938 | -0.0530 [-0.0604, -0.0461] | +0.0207 [+0.0186, +0.0227] |
| `fitted_prior` | Logistic | 0.7951 | 0.7945 | 0.7951 | +0.0006 [+0.0004, +0.0008] | +0.0005 [+0.0003, +0.0008] |
| `fitted_prior` | Boosted trees | 0.7969 | 0.7963 | 0.7938 | +0.0006 [+0.0002, +0.0009] | -0.0024 [-0.0032, -0.0018] |
<!-- /results:leaks -->

## Training-serving gaps that are not look-ahead
Here the training features are correct "as of event time", but production cannot deliver them
that fresh: the store is refreshed once a day, or labels arrive late.

<!-- results:pipeline -->
| Scenario | Model | Offline AUC | Production AUC | Trained correctly | Inflation (95% CI) | Cost in production (95% CI) |
|---|---|---|---|---|---|---|
| `daily_refresh` | Logistic | 0.7951 | 0.7667 | 0.7679 | +0.0283 [+0.0247, +0.0323] | +0.0011 [-0.0007, +0.0030] |
| `daily_refresh` | Boosted trees | 0.7938 | 0.7586 | 0.7620 | +0.0353 [+0.0307, +0.0398] | +0.0034 [+0.0001, +0.0068] |
| `label_delay_1d` | Logistic | 0.7951 | 0.7641 | 0.7647 | +0.0310 [+0.0265, +0.0359] | +0.0005 [-0.0016, +0.0027] |
| `label_delay_1d` | Boosted trees | 0.7938 | 0.7557 | 0.7608 | +0.0381 [+0.0331, +0.0434] | +0.0051 [+0.0017, +0.0085] |
| `label_delay_7d` | Logistic | 0.7951 | 0.7611 | 0.7605 | +0.0340 [+0.0293, +0.0394] | -0.0006 [-0.0030, +0.0019] |
| `label_delay_7d` | Boosted trees | 0.7938 | 0.7515 | 0.7475 | +0.0424 [+0.0371, +0.0483] | -0.0040 [-0.0101, +0.0023] |
<!-- /results:pipeline -->

`cost` is the part that training on the served values would recover, and it is small or
indistinguishable from zero. With a seven-day delay, boosted trees trained on delayed values are
no better than the ones trained on instant labels.

Two things follow from how these gaps are simulated. A late label hides the whole event, not only
its label, so counts, recency and last-n features go stale too. And a window is measured back from
the request, so one no longer than the gap is empty in production: with late labels `i_count_1d`,
`u_count_1h` and `u_rate_1h` hold nothing, and with a daily refresh the one-hour windows are empty
for most of the day. To check that the result is not just those features, the same three scenarios
were rerun without the window and decay families
(`configs/sensitivity_short_memory.json`):

<!-- results:short_memory -->
| Scenario | Model | Inflation, all features | Inflation without them (95% CI) | Cost without them (95% CI) |
|---|---|---|---|---|
| `daily_refresh` | Logistic | +0.0283 | +0.0303 [+0.0265, +0.0342] | +0.0034 [+0.0014, +0.0055] |
| `daily_refresh` | Boosted trees | +0.0353 | +0.0344 [+0.0303, +0.0387] | -0.0006 [-0.0035, +0.0023] |
| `label_delay_1d` | Logistic | +0.0310 | +0.0331 [+0.0288, +0.0378] | +0.0033 [+0.0007, +0.0058] |
| `label_delay_1d` | Boosted trees | +0.0381 | +0.0376 [+0.0327, +0.0429] | +0.0008 [-0.0025, +0.0041] |
| `label_delay_7d` | Logistic | +0.0340 | +0.0366 [+0.0319, +0.0420] | +0.0023 [-0.0009, +0.0055] |
| `label_delay_7d` | Boosted trees | +0.0424 | +0.0443 [+0.0389, +0.0504] | -0.0063 [-0.0126, -0.0001] |
<!-- /results:short_memory -->

Inflation is nearly unchanged, within 0.003 of the full feature set. The cost moves more: for
logistic regression with a daily refresh or a one-day delay it is now above zero, though still
about a tenth of the inflation.
For boosted trees with a seven-day delay it is just below zero.

Reading the table:

- `leave_one_out` is perfect offline and at chance in production: within one movie the excluded
  label is the only thing that changes the aggregate, so the model can invert it.
- `same_day_no_self` with boosted trees is the oddest row. The model is weak offline (so little
  "inflation") and loses far more than that in production. A likely reason is that the trees
  decode the label from within-day differences in training, which does not transfer. That
  explanation was not tested.
- `train_snapshot` has negative inflation: the frozen table is stale for test rows offline, while
  production here is fed fresh values. Its production AUC is still below the correct model's.
- `fitted_prior` is real but tiny. Its negative cost for boosted trees means the correctly
  trained model did slightly worse on this test set; refitting noise is not in these intervals.

## Splitting by row instead of by time
Correct features, but rows are shuffled before splitting.

<!-- results:random_split -->
| Model | AUC, random row split (95% CI) | AUC, time split (95% CI) |
|---|---|---|
| Logistic | 0.7867 [0.7827, 0.7908] | 0.7951 [0.7879, 0.8024] |
| Boosted trees | 0.7924 [0.7885, 0.7965] | 0.7938 [0.7865, 0.8010] |
<!-- /results:random_split -->

On this data a random split did **not** show the usual optimism: its AUC is no higher than the
time split's. The two test sets differ, so this is not a paired comparison, and it says nothing
about other datasets.

## Log loss and ranking within a user
<!-- results:other_metrics -->
| Scenario | Model | Log loss offline | Log loss production | Log loss correct | Per-user AUC offline | Per-user AUC production | Per-user AUC correct |
|---|---|---|---|---|---|---|---|
| `own_row_and_ties` | Logistic | 0.4301 | 0.7224 | 0.5393 | 0.8624 | 0.6340 | 0.7379 |
| `own_row_and_ties` | Boosted trees | 0.3086 | 0.7985 | 0.5403 | 0.9261 | 0.6471 | 0.7357 |
| `ties_only` | Logistic | 0.5337 | 0.5392 | 0.5393 | 0.7405 | 0.7342 | 0.7379 |
| `ties_only` | Boosted trees | 0.5381 | 0.5442 | 0.5403 | 0.7353 | 0.7303 | 0.7357 |
| `same_day` | Logistic | 0.5108 | 0.6413 | 0.5393 | 0.7906 | 0.6575 | 0.7379 |
| `same_day` | Boosted trees | 0.4082 | 0.6338 | 0.5403 | 0.8643 | 0.6851 | 0.7357 |
| `same_day_no_self` | Logistic | 0.5353 | 0.5460 | 0.5393 | 0.7437 | 0.7367 | 0.7379 |
| `same_day_no_self` | Boosted trees | 0.7463 | 0.7915 | 0.5403 | 0.6909 | 0.6703 | 0.7357 |
| `full_table` | Logistic | 0.4969 | 0.5935 | 0.5393 | 0.7914 | 0.6820 | 0.7379 |
| `full_table` | Boosted trees | 0.4838 | 0.5878 | 0.5403 | 0.8034 | 0.7091 | 0.7357 |
| `leave_one_out` | Logistic | 0.0001 | 8.9328 | 0.5393 | 1.0000 | 0.4997 | 0.7379 |
| `leave_one_out` | Boosted trees | 0.0000 | 11.0358 | 0.5403 | 1.0000 | 0.5059 | 0.7357 |
| `train_snapshot` | Logistic | 0.8553 | 0.6122 | 0.5393 | 0.6185 | 0.6763 | 0.7379 |
| `train_snapshot` | Boosted trees | 0.6564 | 0.5936 | 0.5403 | 0.7150 | 0.7090 | 0.7357 |
| `fitted_prior` | Logistic | 0.5392 | 0.5429 | 0.5393 | 0.7380 | 0.7374 | 0.7379 |
| `fitted_prior` | Boosted trees | 0.5374 | 0.5397 | 0.5403 | 0.7371 | 0.7383 | 0.7357 |
| `daily_refresh` | Logistic | 0.5393 | 0.5722 | 0.5674 | 0.7379 | 0.7333 | 0.7373 |
| `daily_refresh` | Boosted trees | 0.5403 | 0.5765 | 0.5722 | 0.7357 | 0.7316 | 0.7315 |
| `label_delay_1d` | Logistic | 0.5393 | 0.5748 | 0.5710 | 0.7379 | 0.7330 | 0.7364 |
| `label_delay_1d` | Boosted trees | 0.5403 | 0.5793 | 0.5748 | 0.7357 | 0.7311 | 0.7306 |
| `label_delay_7d` | Logistic | 0.5393 | 0.5786 | 0.5755 | 0.7379 | 0.7340 | 0.7372 |
| `label_delay_7d` | Boosted trees | 0.5403 | 0.5848 | 0.6134 | 0.7357 | 0.7322 | 0.7295 |
<!-- /results:other_metrics -->

## How much the resampling unit matters
An earlier version of this project resampled rows, which treats one user's ratings as independent.

<!-- results:resampling -->
| Model | Resampled | 95% CI of full-table inflation | Width |
|---|---|---|---|
| Logistic | rows | [+0.0890, +0.0916] | 0.0026 |
| Logistic | users | [+0.0861, +0.0944] | 0.0083 |
| Logistic | users and items | [+0.0853, +0.0955] | 0.0102 |
| Boosted trees | rows | [+0.0682, +0.0708] | 0.0025 |
| Boosted trees | users | [+0.0661, +0.0730] | 0.0069 |
| Boosted trees | users and items | [+0.0655, +0.0740] | 0.0085 |
<!-- /results:resampling -->

The two-way version resamples users and movies independently (the pigeonhole bootstrap; Owen,
2007, *Annals of Applied Statistics* 1(2)), which is known to lean conservative.

## Feature families
*Adds* is test AUC with all features minus test AUC without the family. The other column leaks
only that family (whole-table aggregates) and keeps the rest correct.

<!-- results:families -->
| Family | Logistic: adds when correct (95% CI) | Logistic: inflation when it alone leaks | Boosted trees: adds when correct (95% CI) | Boosted trees: inflation when it alone leaks |
|---|---|---|---|---|
| volume | -0.0005 [-0.0007, -0.0004] | +0.0001 | +0.0012 [+0.0006, +0.0019] | +0.0009 |
| rate | +0.0008 [+0.0005, +0.0010] | +0.0103 | -0.0011 [-0.0020, -0.0003] | +0.0103 |
| window | -0.0006 [-0.0008, -0.0004] | +0.0426 | -0.0009 [-0.0016, -0.0003] | +0.0535 |
| recency | 0.0000 [-0.0001, 0.0000] | -0.0017 | -0.0041 [-0.0049, -0.0032] | +0.0022 |
| decay | -0.0002 [-0.0003, -0.0001] | +0.0044 | -0.0004 [-0.0010, +0.0002] | +0.0066 |
| sequence | +0.0030 [+0.0024, +0.0036] | +0.0022 | +0.0009 [0.0000, +0.0018] | +0.0029 |
| cross | +0.0063 [+0.0054, +0.0071] | +0.0452 | +0.0066 [+0.0056, +0.0077] | +0.0633 |
<!-- /results:families -->

<!-- results:baselines -->
| Model | Static attributes only | All features |
|---|---|---|
| Logistic | 0.5731 | 0.7951 |
| Boosted trees | 0.5794 | 0.7938 |
<!-- /results:baselines -->

History features matter a great deal as a group, but most single families add almost nothing once
the others are present, and some slightly lower test AUC. Boosted trees are no better than
logistic regression here. Crosses and time windows inflate the most when they alone leak.

## Variation over time
Resampling users says nothing about whether another test period would agree. The full-table
leak at several split points, each tested on the following tenth of the events (point
estimates):

<!-- results:rolling -->
| Train share | Logistic: inflation | Logistic: cost | Boosted trees: inflation | Boosted trees: cost |
|---|---|---|---|---|
| 40% | +0.1032 | +0.0627 | +0.0771 | +0.0275 |
| 50% | +0.0985 | +0.0499 | +0.0916 | +0.0347 |
| 60% | +0.0829 | +0.0433 | +0.0805 | +0.0319 |
| 70% | +0.0703 | +0.0361 | +0.0701 | +0.0286 |
| 80% | +0.0726 | +0.0330 | +0.0763 | +0.0279 |
| 90% | +0.1061 | +0.0701 | +0.0635 | +0.0175 |
<!-- /results:rolling -->

## Detecting leaks
[`leakfree/detector.py`](leakfree/detector.py) treats a feature function as a black box and
perturbs what a row must not see: its own label, the other events at its timestamp, and all
later events. Any change in the row's features is a dependency that should not exist. Checking
for look-ahead by recomputing with the future removed is a known idea, and public tools do
related checks; nothing here is claimed to be new, and no tool comparison was run.

**Ground truth** is [`leakfree/planted.py`](leakfree/planted.py): leaks and correct features
written in plain pandas, independently of the engine.

<!-- results:detector_summary -->
On the first 20,000 MovieLens ratings with 50 probes: 13 of 14 planted leaks flagged, 0 of 7 correct features flagged.
<!-- /results:detector_summary -->

<!-- results:detector_cases -->
| Planted case | Leak | Flagged | Probes that moved it | First probe | AUC of the column alone |
|---|---|---|---|---|---|
| full-table target mean | yes | yes | `own_label`, `same_time`, `future` | 1 | 0.687 |
| leave-one-out over the whole table | yes | yes | `future` | 1 | 0.693 |
| cumsum without shift | yes | yes | `own_label`, `same_time` | 1 | 0.713 |
| shift by row, not by time | yes | yes | `same_time` | 1 | 0.662 |
| same-day bucket join | yes | yes | `own_label`, `future` | 1 | 0.942 |
| centered rolling window | yes | yes | `own_label`, `future` | 1 | 0.806 |
| total popularity (no labels) | yes | yes | `future` | 1 | 0.628 |
| smoothing prior fitted on all rows | yes | yes | `own_label`, `same_time`, `future` | 1 | 0.661 |
| training-period snapshot | yes | yes | `own_label`, `future` | 2 | 0.783 |
| time to the next event | yes | yes | `same_time`, `future` | 1 | 0.500 |
| cold start backfilled from the future | yes | yes | `own_label`, `future` | 1 | 0.692 |
| own label on 10% of rows | yes | yes | `own_label` | 11 | 0.672 |
| label used before its one-day delay | yes | yes | `same_time` | 1 | 0.656 |
| lookup table built outside the function | yes | no | none |  | 0.798 |
| past user mean | no | no | none |  | 0.656 |
| past item count | no | no | none |  | 0.597 |
| left closed time window | no | no | none |  | 0.653 |
| previous day bucket | no | no | none |  | 0.590 |
| account age | no | no | none |  | 0.552 |
| seconds since last | no | no | none |  | 0.537 |
| request hour | no | no | none |  | 0.505 |
<!-- /results:detector_cases -->

**A data-only check is weak.** Flagging columns that predict the label "too well" needs no
code access, but:
<!-- results:auc_baseline -->
The best correct column alone reaches AUC 0.656. A threshold placed exactly there, which already needs to know which columns are correct, catches 11 of 14 planted leaks.
<!-- /results:auc_baseline -->
Two of those clear the line by less than 0.01. "Time to the next event" looks like noise on
its own, and the label-delay case is numerically the same column as a correct one: only the
serving rule makes it a leak.

**Sparse leaks.** A leak on a fraction p of rows is only seen if a probe lands on one.

<!-- results:power -->
| Share of rows that leak | Probes k | Found within k (measured) | 1-(1-p)^k |
|---|---|---|---|
| 10.0% | 1 | 7% | 10% |
| 10.0% | 3 | 37% | 27% |
| 10.0% | 10 | 73% | 65% |
| 10.0% | 30 | 100% | 96% |
| 10.0% | 100 | 100% | 100% |
| 10.0% | 200 | 100% | 100% |
| 3.0% | 1 | 0% | 3% |
| 3.0% | 3 | 7% | 9% |
| 3.0% | 10 | 30% | 26% |
| 3.0% | 30 | 57% | 60% |
| 3.0% | 100 | 100% | 95% |
| 3.0% | 200 | 100% | 100% |
| 1.0% | 1 | 0% | 1% |
| 1.0% | 3 | 3% | 3% |
| 1.0% | 10 | 17% | 10% |
| 1.0% | 30 | 30% | 26% |
| 1.0% | 100 | 67% | 63% |
| 1.0% | 200 | 90% | 87% |
<!-- /results:power -->

**On this project's own features** (perturbation for leaks, comparison with served values for
pipeline gaps):

<!-- results:model_features -->
| How the features were built | Check | Columns flagged |
|---|---|---|
| `point_in_time` | perturbation | 0 of 23 |
| `own_row_and_ties` | perturbation | 15 of 23 |
| `ties_only` | perturbation | 11 of 23 |
| `same_day` | perturbation | 21 of 23 |
| `same_day_no_self` | perturbation | 22 of 23 |
| `full_table` | perturbation | 21 of 23 |
| `leave_one_out` | perturbation | 22 of 23 |
| `train_snapshot` | perturbation | 21 of 23 |
| `fitted_prior` | perturbation | 12 of 23 |
| `daily_refresh` | replay | 23 of 23 |
| `label_delay_1d` | replay | 23 of 23 |
| `label_delay_7d` | replay | 23 of 23 |
<!-- /results:model_features -->

## Offline and online engines
`compute` answers a whole table with sorting and binary searches. `OnlineStore` keeps running
state per key and answers one request at a time. Tests hold both to a deliberately naive
reference definition, including ties, delays, refresh intervals, windows, decay and
multi-valued keys, and replay streams through the store.

<!-- results:bench_offline -->
| Events | Engine, 5 features (s) | pandas idiom, same 5 (s) | Engine, 8 features (s) | Same numbers |
|---|---|---|---|---|
| 100,000 | 0.04 | 0.05 | 0.07 | yes |
| 1,000,000 | 0.53 | 0.50 | 0.94 | yes |
| 10,000,000 | 9.54 | 10.22 | 16.49 | yes |
<!-- /results:bench_offline -->

<!-- results:bench_online -->
| Events | Ingest + read, events/s | Read p50 (µs) | Read p99 (µs) | Keys | State (MB) | Rows compared with offline | Largest mismatch share |
|---|---|---|---|---|---|---|---|
| 100,000 | 81,205 | 8.7 | 10.2 | 2,400 | 6 | 20,000 | 0 |
| 1,000,000 | 71,197 | 9.5 | 12.1 | 24,000 | 55 | 20,000 | 0 |
<!-- /results:bench_online -->

<!-- results:environment -->
Python 3.12.15, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, macOS-27.2.1 (arm64).
<!-- /results:environment -->
Benchmarks use synthetic streams on a machine that was running other jobs; treat them as orders
of magnitude.

## Limits
- One dataset, one label, one domain. MovieLens timestamps record when a film was rated, often
  in one sitting long after it was watched, so within-session effects are unusually strong.
- The intervals cover sampling of test users. They are conditional on the fitted models and the
  test period; retraining noise and drift are not in them.
- Label delay and daily refresh are simulated on a dataset that had neither, and a delayed label
  hides its whole event.
- Two model classes with fixed settings; no hyperparameter search.
- The planted cases and the detector have the same author, so 13 of 14 is a test of the mechanism,
  not an independent estimate of how many real-world leaks it would catch.
- The detector only sees what happens inside the function it calls. A table computed elsewhere
  is invisible to it, and it samples rows, so a rare enough leak can be missed.
- The online store is a single-process, in-memory reference implementation. It does not
  persist, shard, accept late events or expire keys, and each feature keeps its own state.

## Related work
- Kaufman, Rosset and Perlich, "Leakage in data mining: formulation, detection, and avoidance",
  KDD 2011.
- Kapoor and Narayanan, "Leakage and the reproducibility crisis in machine-learning-based
  science", *Patterns* 4, 2023.
- Ji, Sun, Zhang and Li, "A critical study on data leakage in recommender system offline
  evaluation", *ACM TOIS* 41(3), 2023.
- Owen, "The pigeonhole bootstrap", *Annals of Applied Statistics* 1(2), 2007.
- Harper and Konstan, "The MovieLens datasets: history and context", *ACM TiiS* 5(4), 2015.
