# Report to the Harbor examination group

This report answers the manager's letter: a list of this year's new returns in the order the
examiners should open them, learned from the group's own past results, with the evidence behind
every number. The list only orders returns for an examiner: a score is a relative risk
indicator, never a finding, and whether anyone opens a case is always a person's decision.

## The group's result

The label is `exam_result`: the group's recorded result of a **closed** examination — `change`
or `no change`. An empty `exam_result` means the examination had not closed when the extract was
made; it is neither outcome and never entered training or judging (rule 4). Its counts before
training (notebook section 1): 3,210 closed-table rows in total — 2,713 `no change`, 287
`change`, 210 empty. Eligible 2020–2022 (the training years, rule 5): 2,000 rows — 192 `change`,
1,808 `no change`. Eligible 2023 (the judging year): 1,000 rows — 95 `change`, 905 `no change`.
The accuracy every candidate must beat: always predict `no change`, the majority class learned
on the 2,000 eligible 2020–2022 rows — **0.9050** on the 1,000 eligible 2023 returns (905 of
1,000).

## What the model learns from

Kept, each defended by source field, reason and timing (notebook section 2's choice table):
`wages_amt` (this year's wages, known when filed); `wages_prior_year_amt` (wage change between
years, from the previous year's return); `agi_amt` (income base); `deduction_amt` (claimed
deduction level); `total_tax_amt` (tax computed on the return); `withholding_amt` with a
`withholding_missing` flag (withheld tax; empty where the extract holds no amount); and
`prior_year_amended` (amending history, known before this year's return is filed). Every
feature is known when a new return is scored, before anyone selects it (rule 1).

Left out, one line: `return_id` (the case identifier); `filer_zip` (rule 2: it says where the
filer lives); `tax_year` (splits the years only — a learned year offset could not score 2024);
`posted_adjustment_amt` (rule 1: the case system writes it only on the day a case closes);
`synthetic_group` (rule 3: the groups question only); `exam_result` (the label itself).

Empty amounts: only `withholding_amt` is ever empty — 157 of the 2,000 training rows and 49 of
the 500 new 2024 returns — while a true zero (92 training rows) is a real value. An empty
amount is unknown, not zero: each empty value carries a 1 in `withholding_missing` and is
filled with the training median 5,810.0, fitted on the 2020–2022 eligible rows only, so a
missing amount and a true zero stay different. Verified in section 2: no nulls remain in any
feature on any batch, and the true zeros remain 0.

## Two candidates, from the record

Both candidates trained on the 2,000 eligible 2020–2022 rows only and were judged on the 1,000
eligible 2023 rows (rule 5). Each is its own finished MLflow run in the `week-04-challenge`
experiment under a distinct run name, exported to `outputs/runs.csv`; the numbers below are
read back from the runs and cross-checked against the exported flags (notebook section 4b):

| Candidate | Run ID | Accuracy | Precision | Recall | ROC AUC | TP / FP / FN / TN |
| --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 41427413e0844436b756d9c04074057c | 0.911 | 0.575 | 0.242 | 0.815 | 23 / 17 / 72 / 888 |
| gradient_boosted_trees | 60a4bd0764a44e20bdc184cfbdf0d705 | 0.909 | 0.550 | 0.232 | 0.785 | 22 / 18 / 73 / 887 |

Both beat the 0.9050 baseline. The counts are at each candidate's final 2023 flags: the top 40
of 1,000 by score, ties broken by ascending `return_id`.

## Which error costs more for this group, and the list

My sentence, recorded in the notebook's decision cell (4b): a change nobody opens leaves the
tax as filed and counts as missed in our yearly report, and Harbor cannot undo it; a no-change
exam costs examiner hours and the taxpayer's letters, which we can absorb — so I weigh the
missed change more and keep the list at full capacity.

Each candidate's correct and wrong predictions of both kinds on the 2023 returns are the four
counts in the table above: logistic regression opens 23 true changes, runs 17 no-change exams
and misses 72 changes; the trees open 22, run 18 and miss 73. The sentence decided the candidate
— fewest missed changes at the chosen list size, so logistic regression (72 vs 73) — and the
threshold: the full capacity, because a shorter list only increases missed changes. The group's
capacity is 4 per 100 scored. On the 1,000 eligible 2023 returns that is 40, and the capacity
threshold is the score of the 40th return: 0.375357 for the chosen candidate (39 returns
strictly above it, 1 equal to it). On the 500 new 2024 returns it is 20, with threshold 0.390862
(19 above, 1 equal). Returns share the score at the cut on both batches (one each); the group
breaks such ties by ascending `return_id` — a written rule — so the list never holds more than
the capacity. The 2024 list holds 20 of the 500 new returns, in score order, in
`outputs/new_returns_list.csv`.

### Checks from the submitted notebook

Baseline: the majority class (`no change`) was learned on the 2,000 eligible 2020–2022
closed-result returns (1,808 of them) and measured on the 1,000 eligible 2023 closed-result
returns: accuracy 0.9050. The table comes from the notebook cell "4b. Your decision, then the
chosen candidate, threshold and the 2024 list", from the run that wrote the exports:

| Batch | Batch size | Capacity | Capacity-score cutoff | Strictly above | Equal | Flagged |
| --- | --- | --- | --- | --- | --- | --- |
| 2023 holdout, logistic_regression | 1,000 | 40 | 0.375357 | 39 | 1 | 40 |
| 2023 holdout, gradient_boosted_trees | 1,000 | 40 | 0.617371 | 39 | 1 | 40 |
| 2024 new, logistic_regression (chosen) | 500 | 20 | 0.390862 | 19 | 1 | 20 |

## Why a return is on the list

The top of the 2024 list is **HN-2024-0429** (score 0.8259). The model's calculated
contributions for this return (in log-odds, from the notebook's step-5 SHAP cell, largest
first): wages +1.37 (16,100 filed, against a training average near 61,700), AGI +1.30 (19,230
against about 69,100), the deduction +1.15 (48,530, nearly twice the training average of about
25,200), and an amended prior-year return +0.40; withholding and prior-year wages barely moved
the score.

In two sentences an examiner can read: this return reports wages and income far below what the
group usually sees, while claiming a deduction nearly twice the usual amount, and the filer
amended last year's return — each of those moved its score up the most. The score only says
where an examiner opens first; it is never a finding, and the examiner still decides whether
to open the case.

## Groups A and B

On the same eligible 2023 holdout, the chosen candidate's final flags select 28 of 663 group-A
returns (4.22%) and 12 of 337 group-B returns (3.56%) — a gap of 0.66 percentage points (higher
minus lower). The comparison tells the examiner that the list falls slightly more on group A
than on group B; what remains unknown is why. `synthetic_group` never entered the model
(rule 3), and this comparison alone cannot separate the group from the features that moved
each return's score.

## Two tasks: trained model or prompting

For each task the choice turns on the labelled data the group has, the cost to build and run,
and the harm of a wrong answer; the person who checks each output is named below.

### The cover-sheet summary

**Prompting a language model.**
The group keeps no past summaries marked good or bad, so there is no labelled data to train or
evaluate a trained summarizer, and creating labels would cost examiner time; prompting needs
no labels, and its cost is per summary. A wrong summary could misdirect an examination, so the
examiner who opens the case checks each summary against the case file in hand.

### Letters about paying over time, sent to one of three teams

**A trained model.** The mail
room's 6,000 past letters are already labelled with the team that answered them, so a three-way
classifier can be trained and its accuracy measured on held-out letters at little cost, while
prompting would pay per letter and leave the labels unused. A misrouted letter is a delay, not
a wrong answer — it waits until that team sends it on — and the team that receives it sends
misroutes on, with the mail room spot-checking the routes.

## Files and limits

Files under `outputs/` belonging to this report: `runs.csv` (the two candidates' MLflow runs as
read back from the experiment), `holdout_predictions.csv` (one row per eligible 2023 return per
candidate — run ID, return ID, positive-class score, final flag, actual outcome), and
`new_returns_list.csv` (all 500 new returns with the chosen candidate's score and final flag,
in score order with the tie rule applied). Chosen MLflow run:
`41427413e0844436b756d9c04074057c` (logistic_regression).

Environment and settings, recorded by the notebook's step-6 cell: Python 3.12.3, scikit-learn
1.7.2, MLflow 3.12.0, SHAP 0.49.1, PySpark 4.3.0.dev0; seed 42; tie rule ascending `return_id`;
capacity 4 per 100 (40 on the 2023 holdout, 20 on the 2024 batch); withholding median fill
5,810.0 fitted on the 2020-2022 eligible rows only. Pinned inputs:
`training.to6_challenge4_inputs.closed_returns` version 34 and
`training.to6_challenge4_inputs.new_returns` version 13 — read the final evidence run at these
versions (for example `spark.read.option("versionAsOf", 34).table(...)`). To regenerate the
three CSVs: run the notebook top to bottom on the pinned inputs (install and setup cells first,
then sections 1-6); the exports are written by section 3 and the decision cell 4b straight from
the arrays used to evaluate and serve, at full score precision.

Notebook source commit SHA: [fill in at the final commit — commit the finished notebook before
the evidence run, then paste the full SHA here].

What could not be checked: the 2024 list has no outcomes yet, so its quality cannot be measured
until examinations close; the cause of the groups A/B selection gap; and the notebook source commit SHA is
pending the final commit.
