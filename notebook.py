# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,1. What exam_result records, its counts, and the baseline
# 1. Know the group's result (outcome 1; rules 4 and 5).
# The label is exam_result: the group's recorded result of a CLOSED examination —
# 'change' or 'no change'. A blank or NULL exam_result means the examination had not closed
# when the extract was made: it is NEITHER outcome (rule 4) and is never a label.
from pyspark.sql import functions as F

closed = spark.table(CLOSED_TABLE)

# 1a. Discovery first: every exam_result value exactly as stored (NULL and blank kept apart),
#     before any filter on the column.
raw_values = (closed.groupBy(F.col("exam_result").alias("exam_result_as_stored"))
                     .agg(F.count("*").alias("rows"))
                     .orderBy(F.desc("rows")))
display(raw_values)

# Map stored values to the label; anything beyond change / no change / blank surfaces
# as UNEXPECTED and fails the assert below, so no silent re-mapping can happen.
def label_of(col):
    trimmed = F.trim(F.coalesce(col, F.lit("")))
    return (F.when(col.isNull() | (trimmed == F.lit("")), F.lit("not closed (neither outcome)"))
             .when(F.lower(trimmed) == F.lit("change"), F.lit("change"))
             .when(F.lower(trimmed) == F.lit("no change"), F.lit("no change"))
             .otherwise(F.concat(F.lit("UNEXPECTED: "), col.cast("string"))))

# 1b. Label counts by tax year: change vs no change vs not closed.
by_year = (closed.withColumn("label", label_of(F.col("exam_result")))
                 .groupBy("tax_year", "label")
                 .agg(F.count("*").alias("returns"))
                 .orderBy("tax_year", "label"))
display(by_year)
assert by_year.filter(F.col("label").startswith("UNEXPECTED")).limit(1).count() == 0, \
    "exam_result holds values other than change / no change / blank"

# 1c. Eligible rows and the majority-class baseline every candidate must beat.
#     Rule 5: learn from tax years 2020-2022, judge on 2023. Only closed results are eligible.
eligible = closed.filter(label_of(F.col("exam_result")).isin("change", "no change"))
train = eligible.filter(F.col("tax_year").between(2020, 2022))
holdout = eligible.filter(F.col("tax_year") == 2023)

def label_counts(df):
    return {r["label"]: r["returns"] for r in
            df.groupBy(label_of(F.col("exam_result")).alias("label"))
              .agg(F.count("*").alias("returns")).collect()}

train_counts, holdout_counts = label_counts(train), label_counts(holdout)
n_train, n_holdout = sum(train_counts.values()), sum(holdout_counts.values())
assert n_train > 0 and n_holdout > 0, "Need eligible closed results in both the train years and 2023"

# Majority class learned on the 2020-2022 eligible rows; its accuracy measured on the 2023 holdout.
BASELINE_LABEL = max(train_counts, key=train_counts.get)
BASELINE_ACCURACY = holdout_counts.get(BASELINE_LABEL, 0) / n_holdout

print(f"Baseline to beat: always predict '{BASELINE_LABEL}'")
print(f"  learned from 2020-2022 eligible closed returns: {train_counts[BASELINE_LABEL]}/{n_train} "
      f"= {train_counts[BASELINE_LABEL] / n_train:.4f} of the training labels")
print(f"  measured on the 2023 eligible holdout: {holdout_counts.get(BASELINE_LABEL, 0)}/{n_holdout} "
      f"= {BASELINE_ACCURACY:.4f} accuracy")
print(f"2023 holdout labels: {holdout_counts}")

# Check table for the report: what the baseline was learned from and measured on.
display(spark.createDataFrame([
    {"rows": "majority learned from", "tax_years": "2020-2022", "eligible_returns": n_train,
     "change": train_counts.get("change", 0), "no_change": train_counts.get("no change", 0),
     "majority_class": BASELINE_LABEL, "accuracy_on_2023": "n/a"},
    {"rows": "baseline measured on", "tax_years": "2023", "eligible_returns": n_holdout,
     "change": holdout_counts.get("change", 0), "no_change": holdout_counts.get("no change", 0),
     "majority_class": BASELINE_LABEL, "accuracy_on_2023": f"{BASELINE_ACCURACY:.4f}"},
]))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,2. Feature choice, defense, and the missing-vs-zero handling
# 2. Choose what the model may learn from (outcome 2; rules 1 to 3).
# Rule 1: only fields known when a new return is scored, before anyone selects it.
# Rule 2: nothing that identifies the filer or where the filer lives.
# Rule 3: synthetic_group is for the groups question only, never a feature.
from pyspark.sql import functions as F

new = spark.table(NEW_TABLE)

# 2a. Discovery: where are amounts actually empty? Every candidate field, both batches.
CANDIDATE_COLS = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
                  "total_tax_amt", "withholding_amt", "prior_year_amended"]

def amount_profile(df, batch):
    row = df.agg(
        F.count("*").alias("rows"),
        *[F.sum(F.col(c).isNull().cast("long")).alias(f"{c}__null") for c in CANDIDATE_COLS],
        *[F.sum((F.col(c) == 0).cast("long")).alias(f"{c}__zero") for c in CANDIDATE_COLS],
    ).first()
    return [{"batch": batch, "field": c, "rows": row["rows"],
             "null_amounts": row[f"{c}__null"], "true_zeros": row[f"{c}__zero"]}
            for c in CANDIDATE_COLS]

profile = spark.createDataFrame(
    amount_profile(eligible, "closed_returns, eligible 2020-2023") +
    amount_profile(new, "new_returns, 2024"))
display(profile)

# 2b. The choice, each kept feature defended by source, reason and timing.
FEATURE_CHOICES = [
    {"feature": "wages_amt", "source_field": "wages_amt",
     "known_when": "when the return is filed, before selection",
     "reason": "this year's wages; a core filing signal"},
    {"feature": "wages_prior_year_amt", "source_field": "wages_prior_year_amt",
     "known_when": "previous year's return, before this one is filed",
     "reason": "wage change between years; known before selection"},
    {"feature": "agi_amt", "source_field": "agi_amt",
     "known_when": "when the return is filed, before selection",
     "reason": "income base of the return"},
    {"feature": "deduction_amt", "source_field": "deduction_amt",
     "known_when": "when the return is filed, before selection",
     "reason": "claimed deduction level"},
    {"feature": "total_tax_amt", "source_field": "total_tax_amt",
     "known_when": "when the return is filed, before selection",
     "reason": "tax computed on the return"},
    {"feature": "withholding_amt (+ withholding_missing flag)", "source_field": "withholding_amt",
     "known_when": "when the return is filed, but empty where the extract holds no amount",
     "reason": "withholding is informative, but an empty amount is unknown, not zero: kept with a 0/1 missing flag and a training-median fill so the two never merge"},
    {"feature": "prior_year_amended", "source_field": "prior_year_amended",
     "known_when": "before this year's return is filed",
     "reason": "amending history; known before selection"},
]
display(spark.createDataFrame(FEATURE_CHOICES))

LEFT_OUT = ("Left out, one line: return_id (the case identifier, not a feature); filer_zip (rule 2: "
            "it says where the filer lives); tax_year (used only to split the years, and a learned "
            "year offset could not score 2024); posted_adjustment_amt (rule 1: the case system "
            "writes it only on the day a case closes, after selection); synthetic_group (rule 3: "
            "for the groups question only); exam_result (the label itself).")
print(LEFT_OUT)

# 2c. Build the feature frame. The median is fitted on the 2020-2022 eligible rows only,
#     so no 2023 or 2024 information reaches training.
FEATURE_COLS = ["wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
                "total_tax_amt", "withholding_amt", "withholding_missing", "prior_year_amended"]

WITHHOLDING_MEDIAN = (train.filter(F.col("withholding_amt").isNotNull())
                          .agg(F.percentile_approx("withholding_amt", 0.5).alias("med"))
                          .first()["med"])

def model_features(df):
    """IDs, the label when present, and the model inputs — nothing that identifies the
    filer or where the filer lives, and no synthetic_group (rules 2 and 3)."""
    keep = ["return_id", "tax_year"] + (["exam_result"] if "exam_result" in df.columns else [])
    return (df.select(
        *keep,
        "wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
        "total_tax_amt", "prior_year_amended",
        F.col("withholding_amt").isNull().cast("int").alias("withholding_missing"),
        F.coalesce(F.col("withholding_amt"), F.lit(float(WITHHOLDING_MEDIAN))).alias("withholding_amt"))
        .select(*keep, *FEATURE_COLS))

X_train, X_holdout, X_new = model_features(train), model_features(holdout), model_features(new)

# 2d. Verify: no nulls left in any feature column, on any batch.
for name, X in (("train 2020-2022", X_train), ("holdout 2023", X_holdout), ("new 2024", X_new)):
    leftover = X.agg(*[F.sum(F.col(c).isNull().cast("long")).alias(c) for c in FEATURE_COLS]).first()
    assert all(v == 0 for v in leftover.asDict().values()), f"{name}: nulls remain: {leftover.asDict()}"

# 2e. Verify: a missing amount and a true zero stay different after the fill.
raw_missing = train.filter(F.col("withholding_amt").isNull()).count()
raw_zero = train.filter(F.col("withholding_amt") == 0).count()
missing_vs_zero = (X_train.groupBy("withholding_missing")
    .agg(F.count("*").alias("rows"),
         F.sum((F.col("withholding_amt") == 0).cast("long")).alias("kept_true_zero"),
         F.sum((F.col("withholding_amt") == WITHHOLDING_MEDIAN).cast("long")).alias("filled_with_median")))
display(missing_vs_zero)
print(f"Raw 2020-2022 eligible: {raw_missing} empty withholding amounts, {raw_zero} true zeros; "
      f"training median fill = {WITHHOLDING_MEDIAN}")

display(X_train.limit(5))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,3. Two candidates of different model types, each its own MLflow run
# 3. Train and record two candidates (outcome 3; rules 5, 6 and 7).
# Rule 5: only the 2020-2022 eligible rows train anything (the scaler inside the logistic
#         pipeline is fitted on those rows alone); the 2023 eligible rows only judge.
# Rule 6: two candidates of DIFFERENT model types, each recorded as its own MLflow run.
# Rule 7: the judged batch is the 1000 eligible 2023 returns, so capacity is 4 per 100 = 40.
#         Final flags: top 40 by score, ties broken by ascending return_id (the written tie rule).
import mlflow
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score

SEED = 42
TIE_RULE = "ascending return_id"

train_pdf, hold_pdf, new_pdf = X_train.toPandas(), X_holdout.toPandas(), X_new.toPandas()
A_train = train_pdf[FEATURE_COLS].astype(float).to_numpy()
A_hold = hold_pdf[FEATURE_COLS].astype(float).to_numpy()
A_new = new_pdf[FEATURE_COLS].astype(float).to_numpy()
y_train = (train_pdf["exam_result"] == "change").astype(int).to_numpy()
y_hold = (hold_pdf["exam_result"] == "change").astype(int).to_numpy()
ids_hold = hold_pdf["return_id"].tolist()
ids_new = new_pdf["return_id"].tolist()

CAPACITY = int(4 * len(y_hold) / 100)   # rule 7: hundreds counted on the judged 2023 batch
assert CAPACITY >= 1, "holdout too small for the capacity rule"

def final_flags(scores, ids, capacity):
    """Top-`capacity` returns by score; ties broken by ascending return_id (rule 7)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
    cut_score = float(scores[order[capacity - 1]])
    flags = np.zeros(len(scores), dtype=int)
    for i in order[:capacity]:
        flags[i] = 1
    return flags, cut_score

def policy_metrics(y_true, flags):
    tp = int(((flags == 1) & (y_true == 1)).sum())
    fp = int(((flags == 1) & (y_true == 0)).sum())
    fn = int(((flags == 0) & (y_true == 1)).sum())
    tn = int(((flags == 0) & (y_true == 0)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "accuracy": (tp + tn) / len(y_true)}

CANDIDATES = {
    "logistic_regression": Pipeline([("scale", StandardScaler()),
                                     ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "gradient_boosted_trees": GradientBoostingClassifier(random_state=SEED),
}

mlflow.set_experiment(EXPERIMENT)
RUN_IDS, RUN_MODELS, HOLDOUT, NEW_SCORES = {}, {}, {}, {}

for name, model in CANDIDATES.items():
    model.fit(A_train, y_train)                          # 2020-2022 eligible rows only
    scores_hold = model.predict_proba(A_hold)[:, 1]
    flags, cut_score = final_flags(scores_hold, ids_hold, CAPACITY)
    m = policy_metrics(y_hold, flags)
    NEW_SCORES[name] = model.predict_proba(A_new)[:, 1]  # scores only: step 4 sets the list
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({"model_type": name,
                           "features": ",".join(FEATURE_COLS),
                           "train_years": "2020-2022", "holdout_year": 2023,
                           "n_train": int(len(y_train)), "n_holdout": int(len(y_hold)),
                           "capacity": CAPACITY, "tie_rule": TIE_RULE,
                           "positive_class": "change", "seed": SEED,
                           "withholding_median_fill": float(WITHHOLDING_MEDIAN)})
        mlflow.log_metrics({**m, "roc_auc": float(roc_auc_score(y_hold, scores_hold)),
                            "capacity_cutoff_score": cut_score})
        mlflow.sklearn.log_model(model, "model")
    RUN_IDS[name] = run.info.run_id
    RUN_MODELS[name] = model
    HOLDOUT[name] = {"flags": flags, "scores": scores_hold, "cut": cut_score}
    print(f"{name}: run {run.info.run_id}; accuracy {m['accuracy']:.4f} vs baseline "
          f"{BASELINE_ACCURACY:.4f}; precision {m['precision']:.4f}; recall {m['recall']:.4f}")

# Compare the candidates from what the RUNS recorded (read back from MLflow, not local
# variables), beside the accuracy every candidate must beat.
rows = []
for name, run_id in RUN_IDS.items():
    r = mlflow.get_run(run_id)
    met = r.data.metrics
    rows.append({"candidate": r.data.tags.get("mlflow.runName"), "run_id": run_id,
                 "accuracy_2023": met["accuracy"], "roc_auc": met["roc_auc"],
                 "precision": met["precision"], "recall": met["recall"],
                 "tp": met["tp"], "fp": met["fp"], "fn": met["fn"], "tn": met["tn"],
                 "baseline_accuracy": BASELINE_ACCURACY,
                 "beats_baseline": bool(met["accuracy"] > BASELINE_ACCURACY)})
display(spark.createDataFrame(rows))

# COMMAND ----------

# DBTITLE 1,Given: export the two candidate runs
# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,3. Export this execution's two runs to outputs/runs.csv
# 3 (continued). Write outputs/runs.csv from THIS execution's two MLflow runs (outcome 3).
export_candidate_runs(RUN_IDS["logistic_regression"], RUN_IDS["gradient_boosted_trees"])
import pandas as pd

print("Wrote", OUTPUTS / "runs.csv")
display(pd.read_csv(OUTPUTS / "runs.csv"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,4a. 2023 errors of both kinds per candidate, at capacity and stricter cutoffs
# 4a. Evidence for the decision (outcome 4; rule 7). No choice is made in this cell.
# Confusion counts at each candidate's FINAL 2023 flags (capacity = 4 per 100 of the closed-result
# 2023 returns), read back from the MLflow runs, then re-derived from the flags as a cross-check.
import numpy as np
import pandas as pd
import mlflow

def top_k_flags(scores, ids, k):
    """Top-k by score; ties broken by ascending return_id (TIE_RULE). Never more than k."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
    flags = np.zeros(len(scores), dtype=int)
    flags[order[:k]] = 1
    return flags

rows = []
for name, run_id in RUN_IDS.items():
    met = mlflow.get_run(run_id).data.metrics
    recomputed = policy_metrics(y_hold, HOLDOUT[name]["flags"])
    for key in ("tp", "fp", "fn", "tn"):
        assert int(met[key]) == recomputed[key], f"{name}: run metric {key} disagrees with the flags"
    rows.append({"candidate": name, "run_id": run_id, "flagged": int(HOLDOUT[name]["flags"].sum()),
                 "tp_change_opened": int(met["tp"]),
                 "fp_no_change_opened": int(met["fp"]),
                 "fn_change_missed": int(met["fn"]),
                 "tn_no_change_left": int(met["tn"]),
                 "precision": round(met["precision"], 4), "recall": round(met["recall"], 4),
                 "accuracy": met["accuracy"], "baseline_accuracy": BASELINE_ACCURACY})
print(f"2023 holdout: {len(y_hold)} closed-result returns, {int(y_hold.sum())} changes; capacity {CAPACITY}.")
display(pd.DataFrame(rows))

# How a stricter cutoff (fewer than capacity) changes the two errors, on the same 2023 results.
sweep = []
for name in RUN_IDS:
    for per_100 in (1, 2, 3, 4):
        k = int(per_100 * len(y_hold) / 100)
        m = policy_metrics(y_hold, top_k_flags(HOLDOUT[name]["scores"], ids_hold, k))
        sweep.append({"candidate": name, "per_100": per_100, "flagged": k,
                      "fp_no_change_opened": m["fp"], "fn_change_missed": m["fn"],
                      "tp": m["tp"], "precision": round(m["precision"], 4), "recall": round(m["recall"], 4)})
display(pd.DataFrame(sweep))

# COMMAND ----------

# DBTITLE 1,4b. Your decision, then the chosen candidate, threshold and the 2024 list
# 4b. The decision is yours (CHALLENGE.md: "The decisions are yours"). Fill in both lines from 4a.
# COSTLIER_ERROR: "missed_change" (a change nobody opens: FN) or "no_change_exam" (an exam that
#                 closes with no change: FP).
# LIST_PER_100:   4 = the full capacity; 1-3 = a stricter, shorter list (show its effect from 4a).
COSTLIER_ERROR = "missed_change"
COSTLIER_ERROR_REASON = ("A change nobody opens leaves the tax as filed and counts as missed in our yearly report, "
                        "and Harbor cannot undo it; a no-change exam costs examiner hours and the taxpayer's letters, "
                        "which we can absorb. So I weigh the missed change more and keep the list at full capacity.")
LIST_PER_100 = 4

if COSTLIER_ERROR not in ("missed_change", "no_change_exam") or not COSTLIER_ERROR_REASON.strip() \
        or LIST_PER_100 not in (1, 2, 3, 4):
    raise ValueError("Set COSTLIER_ERROR, COSTLIER_ERROR_REASON and LIST_PER_100 above, then rerun.")

# Choose the candidate by that sentence: fewest of the costlier error on 2023 at the chosen list size;
# ties go to fewer of the other error.
k_hold = int(LIST_PER_100 * len(y_hold) / 100)
costly, other = (("fn", "fp") if COSTLIER_ERROR == "missed_change" else ("fp", "fn"))
choice_rows = []
for name in RUN_IDS:
    m = policy_metrics(y_hold, top_k_flags(HOLDOUT[name]["scores"], ids_hold, k_hold))
    choice_rows.append({"candidate": name, "flagged": k_hold, **m})
choice = pd.DataFrame(choice_rows).sort_values([costly, other]).reset_index(drop=True)
CHOSEN = choice.loc[0, "candidate"]
CHOSEN_RUN_ID = RUN_IDS[CHOSEN]
FINAL_HOLDOUT_FLAGS = top_k_flags(HOLDOUT[CHOSEN]["scores"], ids_hold, k_hold)  # used again in step 5
print(f"Costlier error: {COSTLIER_ERROR}. {COSTLIER_ERROR_REASON}")
print(f"Chosen: {CHOSEN} (run {CHOSEN_RUN_ID}), {LIST_PER_100} per 100.")
display(choice)

# Score 2024 with the chosen candidate. Capacity counted on the 500 returns the list is read from.
scores_new = NEW_SCORES[CHOSEN]
CAPACITY_2024 = int(4 * len(scores_new) / 100)
k_new = int(LIST_PER_100 * len(scores_new) / 100)
flags_new = top_k_flags(scores_new, ids_new, k_new)

# Exports, written straight from the arrays used to evaluate / serve, at full score precision.
holdout_export = pd.concat([
    pd.DataFrame({"run_id": RUN_IDS[name], "return_id": ids_hold,
                  "change_score": HOLDOUT[name]["scores"],
                  "selected": HOLDOUT[name]["flags"].astype(int),   # the flags the run's metrics count
                  "actual_change": y_hold.astype(int)})
    for name in RUN_IDS], ignore_index=True)
holdout_export.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

new_list = pd.DataFrame({"return_id": ids_new, "change_score": scores_new, "selected": flags_new.astype(int)})
new_list = new_list.sort_values(["change_score", "return_id"], ascending=[False, True]).reset_index(drop=True)
new_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")
if LIST_PER_100 < 4:   # a stricter cutoff is reported separately, beside the capacity flags
    pd.DataFrame({"run_id": CHOSEN_RUN_ID, "return_id": ids_hold, "change_score": HOLDOUT[CHOSEN]["scores"],
                  "selected": FINAL_HOLDOUT_FLAGS, "actual_change": y_hold.astype(int)}) \
        .to_csv(OUTPUTS / "holdout_stricter_cutoff.csv", index=False, float_format="%.17g")

# Check table ("What to submit"): baseline, then each candidate on 2023 and the chosen one on 2024.
def cut_row(label, scores, ids, flags):
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], ids[i]))
    cap = int(4 * len(scores) / 100)
    cut = float(scores[order[cap - 1]])
    return {"batch": label, "batch_size": len(scores), "capacity": cap, "capacity_cutoff_score": cut,
            "n_strictly_above": int((scores > cut).sum()), "n_equal": int((scores == cut).sum()),
            "n_flagged": int(flags.sum())}

check = [cut_row(f"2023 holdout, {n}", HOLDOUT[n]["scores"], ids_hold, HOLDOUT[n]["flags"]) for n in RUN_IDS]
if LIST_PER_100 < 4:
    check.append(cut_row(f"2023 holdout, {CHOSEN}, final {LIST_PER_100}/100", HOLDOUT[CHOSEN]["scores"],
                         ids_hold, FINAL_HOLDOUT_FLAGS))
check.append(cut_row(f"2024 new, {CHOSEN}", scores_new, ids_new, flags_new))
print(f"Baseline: majority class learned and measured as in step 1; accuracy {BASELINE_ACCURACY}.")
display(pd.DataFrame(check))

# Cross-check the files against the decision: re-read them and recount.
h = pd.read_csv(OUTPUTS / "holdout_predictions.csv")
for name, run_id in RUN_IDS.items():
    part = h[h.run_id == run_id]
    assert len(part) == len(y_hold) and part.selected.sum() == CAPACITY
    met = mlflow.get_run(run_id).data.metrics
    assert int(((part.selected == 1) & (part.actual_change == 1)).sum()) == int(met["tp"])
    assert int(((part.selected == 1) & (part.actual_change == 0)).sum()) == int(met["fp"])
n = pd.read_csv(OUTPUTS / "new_returns_list.csv")
assert len(n) == 500 and n.selected.sum() == k_new <= CAPACITY_2024 and n.selected.iloc[:k_new].all()
print(f"Wrote holdout_predictions.csv ({len(h)} rows) and new_returns_list.csv ({k_new} of {len(n)} selected).")
display(n[n.selected == 1])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,5. What moved the top 2024 score, and how the list falls on groups A and B
# 5. Make the list defensible (outcome 5; rules 3 and 8). Run 4b first: it sets CHOSEN, new_list
#    and FINAL_HOLDOUT_FLAGS. synthetic_group is read here only, never fed to the model (rule 3).
import numpy as np
import pandas as pd

if "CHOSEN" not in globals() or "FINAL_HOLDOUT_FLAGS" not in globals():
    raise ValueError("Run 4b (your decision cell) first.")

# 5a. The return at the top of the 2024 list, and each feature's push on its score.
model = RUN_MODELS[CHOSEN]
top_id = new_list.iloc[0]["return_id"]
top_pos = ids_new.index(top_id)
assert new_list.iloc[0]["selected"] == 1 and np.isclose(new_list.iloc[0]["change_score"], scores_new[top_pos])

if hasattr(model, "steps"):
    # The pipeline was fitted on unlabelled arrays, so pass the final estimator the SCALED rows,
    # labelled with the feature names (as the pushes docstring asks).
    scaler, estimator = model[:-1], model[-1]
    X_bg = pd.DataFrame(scaler.transform(A_train), columns=FEATURE_COLS)
    X_row = pd.DataFrame(scaler.transform(A_new[[top_pos]]), columns=FEATURE_COLS)
else:
    raise NotImplementedError("4a/4b chose logistic regression on these results; add the tree path if that changes.")

top_pushes = pushes(estimator, X_bg, X_row)
top_pushes = top_pushes.rename(columns={"value": "scaled_value"})
top_pushes["as_filed"] = top_pushes["feature"].map(dict(zip(FEATURE_COLS, A_new[top_pos])))
top_pushes["training_average"] = top_pushes["feature"].map(dict(zip(FEATURE_COLS, A_train.mean(axis=0))))
print(f"Top of the 2024 list: {top_id}, score {scores_new[top_pos]:.4f} ({CHOSEN}, run {CHOSEN_RUN_ID}).")
display(top_pushes[["feature", "as_filed", "training_average", "push"]])

# 5b. How much of group A's and group B's 2023 closed-result returns the final list takes.
groups = spark.table(CLOSED_TABLE).select("return_id", "synthetic_group").toPandas()
assert groups["return_id"].is_unique
group_of = dict(zip(groups["return_id"], groups["synthetic_group"]))
by_group = (pd.DataFrame({"synthetic_group": [group_of[r] for r in ids_hold],
                          "selected": FINAL_HOLDOUT_FLAGS, "actual_change": y_hold})
            .groupby("synthetic_group")
            .agg(scored=("selected", "size"), selected=("selected", "sum"),
                 actual_changes=("actual_change", "sum"))
            .assign(selection_rate=lambda d: d["selected"] / d["scored"],
                    change_rate=lambda d: d["actual_changes"] / d["scored"]))
assert by_group["scored"].sum() == len(y_hold) and by_group["selected"].sum() == FINAL_HOLDOUT_FLAGS.sum()
gap_pp = 100 * (by_group["selection_rate"].max() - by_group["selection_rate"].min())
display(by_group.reset_index())
print(f"Selection-rate gap: {gap_pp:.2f} percentage points (higher minus lower). "
      "This comparison alone cannot say what caused the difference.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,6. Technique choices for the two tasks, and the facts SUBMISSION.md cites
# 6. Two tasks: trained model or prompting (outcome 6), and the facts SUBMISSION.md cites.
# The technique choices are the group's judgments (CHALLENGE.md: "The decisions are yours"):
# set TASK1_CHOICE and TASK2_CHOICE below, then rerun to record them. Until then they print as
# undecided, and SUBMISSION.md carries them as proposals, not decisions.
import sys
import sklearn, mlflow, shap, pyspark

TASK1_CHOICE = "prompting"   # "prompting" or "trained_model" — the cover-sheet summary
TASK2_CHOICE = "trained_model"   # "prompting" or "trained_model" — routing letters to one of three teams

TASKS = [
    {"task": "cover-sheet summary",
     "labelled_data": "none: Harbor keeps no past summaries marked good or bad",
     "cost": "a trained summarizer first needs labels someone must create; prompting needs none",
     "harm_if_wrong": "a misleading summary can misdirect an examination",
     "who_checks": "the examiner who opens the case, against the case file in hand"},
    {"task": "letters about paying over time, to one of three teams",
     "labelled_data": "6000 past letters, each marked with the team that answered it",
     "cost": "training is cheap on labels that already exist; prompting pays per letter and uses no labels",
     "harm_if_wrong": "a misrouted letter waits until that team sends it on (delay, not a wrong answer)",
     "who_checks": "the team that receives it sends misroutes on; the mail room spot-checks the routes"},
]
for t, choice in zip(TASKS, (TASK1_CHOICE, TASK2_CHOICE)):
    t["choice"] = choice if choice in ("prompting", "trained_model") else "(not yet decided)"
display(spark.createDataFrame(TASKS))

# Facts for SUBMISSION.md's Files-and-limits section, read from this execution.
def input_version(table):
    try:
        return int(spark.sql(f"DESCRIBE HISTORY {table}").agg({"version": "max"}).first()[0])
    except Exception as e:
        return f"unavailable ({type(e).__name__})"

SUBMISSION_FACTS = {
    "chosen_candidate": CHOSEN,
    "chosen_run_id": CHOSEN_RUN_ID,
    "baseline_accuracy_2023": BASELINE_ACCURACY,
    "capacity_2023": CAPACITY,
    "capacity_2024": int(4 * len(scores_new) / 100),
    "seed": SEED,
    "tie_rule": TIE_RULE,
    "python": sys.version.split()[0],
    "scikit_learn": sklearn.__version__,
    "mlflow": mlflow.__version__,
    "shap": shap.__version__,
    "pyspark": pyspark.__version__,
    "closed_returns_version": input_version(CLOSED_TABLE),
    "new_returns_version": input_version(NEW_TABLE),
}
print(SUBMISSION_FACTS)

# COMMAND ----------

# DBTITLE 1,Report support: cutoff tradeoff reshaped for a chart
# Report support: the 4a cutoff comparison reshaped for a chart. Adds no new analysis:
# recomputes the same counts from the holdout scores the 4a/4b cells already used.
import pandas as pd

rows = []
for name in RUN_IDS:
    for k_per_100 in (1, 2, 3, 4):
        k = int(k_per_100 * len(y_hold) / 100)
        m = policy_metrics(y_hold, top_k_flags(HOLDOUT[name]["scores"], ids_hold, k))
        rows.append({"list_per_100": k_per_100,
                     "series": f"{name.replace('_', ' ')} — changes missed",
                     "count": int(m["fn"])})
        rows.append({"list_per_100": k_per_100,
                     "series": f"{name.replace('_', ' ')} — no-change exams",
                     "count": int(m["fp"])})
chart_cutoffs = pd.DataFrame(rows).sort_values(["series", "list_per_100"])
display(chart_cutoffs)

# COMMAND ----------

# DBTITLE 1,Harbor exam list: key findings and the 2024 rankings
# MAGIC %md
# MAGIC # Harbor exam list: key findings and the 2024 rankings
# MAGIC
# MAGIC The group's own closed-exam history produced a ranked examination list for the 500 new 2024 returns. The chosen model, logistic regression, beat the no-change baseline (0.911 vs 0.9050 accuracy on the 2023 holdout) and missed fewer changes than the tree candidate (72 vs 73). Weighing a missed change as the costlier error, the list runs at full capacity — 20 of the 500 new returns — with HN-2024-0429 on top. The list falls on 4.22% of group-A returns and 3.56% of group-B returns, a 0.66 percentage-point gap whose cause the comparison alone cannot show.
# MAGIC
# MAGIC ## The task and the bar every candidate must beat
# MAGIC
# MAGIC The label is `exam_result`, the recorded result of a **closed** examination: `change` (287 returns) or `no change` (2,713). An empty result (210 returns) means the examination had not closed — neither outcome, never trained or judged on. Training used the 2,000 eligible 2020–2022 returns (192 changes); judging used the 1,000 eligible 2023 returns (95 changes). The bar to beat: always predicting `no change` scores 0.9050 on the 2023 returns. :citation[notebook_cell.6c6b9f54-cd90-4570-9c68-dbec9fcfd96d]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/6c6b9f54-cd90-4570-9c68-dbec9fcfd96d/result/0
# MAGIC :::
# MAGIC
# MAGIC ## What the model learned from
# MAGIC
# MAGIC Eight features, all known when a return is scored, before anyone selects it: this year's wages, prior-year wages, AGI, the claimed deduction, total tax, withholding (with a missing flag), and whether last year's return was amended. The case identifier, filer ZIP, tax year, the post-close adjustment amount and the synthetic group label were all excluded. Only withholding is ever empty — 257 of the 3,000 eligible 2020–2023 rows and 49 of the 500 new 2024 returns — while a true zero (138 rows) is a real value; each empty amount gets a flag and the training median (5,810), so missing and zero stay distinct. :citation[notebook_cell.d68f8e86-9727-443d-b8d4-9ff67dc20d42]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/d68f8e86-9727-443d-b8d4-9ff67dc20d42/result/0
# MAGIC :::
# MAGIC
# MAGIC ## Two candidates, both above the bar
# MAGIC
# MAGIC Logistic regression scored 0.911 accuracy, 0.575 precision, 0.242 recall and 0.815 ROC AUC on the 2023 holdout; the gradient-boosted trees scored 0.909, 0.550, 0.232 and 0.785. Both beat the 0.9050 baseline, and each is recorded as its own finished MLflow run and exported to `outputs/runs.csv`. :citation[notebook_cell.d45938bf-7cb2-4cf9-a56a-e2f52a6a1270] :citation[notebook_cell.2992f54d-ed88-4b45-9817-47a758c1dea7]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/ade93a84-490c-47ff-afeb-cfaf0cd6a541/result/1
# MAGIC :::
# MAGIC
# MAGIC ## The decision: which error costs more, and the cutoff
# MAGIC
# MAGIC A missed change weighs more than a wasted no-change exam — a change nobody opens leaves the tax as filed and cannot be undone — so the list runs at full capacity, 4 per 100. At that size logistic regression misses 72 changes against the trees' 73, the deciding margin.
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/b8b6302c-f104-42aa-a138-6a4dece4e86f/visualization/86df9dd4-612c-4e19-a5ff-272fe76e70a4
# MAGIC :::
# MAGIC
# MAGIC The chart shows the trade the decision refused: cutting the list to 1 per 100 would run only about 4 no-change exams but miss 89 of the 95 changes. Capacity cutoffs (the score of the last return taken): 0.3754 for logistic regression on 2023 (39 strictly above, 1 equal), 0.3909 on 2024 (19 above, 1 equal). Ties break by ascending return ID, so the list never exceeds capacity. :citation[notebook_cell.ade93a84-490c-47ff-afeb-cfaf0cd6a541] :citation[notebook_cell.3d84c051-d8f0-4da8-87df-82cb1eee6d57]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/3d84c051-d8f0-4da8-87df-82cb1eee6d57/result/3
# MAGIC :::
# MAGIC
# MAGIC ## The 2024 list
# MAGIC
# MAGIC Twenty of the 500 new returns, in score order, exported to `outputs/new_returns_list.csv`. :citation[notebook_cell.3d84c051-d8f0-4da8-87df-82cb1eee6d57]
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/3d84c051-d8f0-4da8-87df-82cb1eee6d57/result/5
# MAGIC :::
# MAGIC
# MAGIC ## What moved the top return's score
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/d2d1346f-ec6d-443f-903f-24eb59aee88e/result/1
# MAGIC :::
# MAGIC
# MAGIC HN-2024-0429 (score 0.8259) reports wages of 16,100 and AGI of 19,230 — far below training averages near 61,700 and 69,100 — while claiming a 48,530 deduction, about twice the average, and amending last year's return. Those four pushed the log-odds up most (+1.37, +1.30, +1.15, +0.40). The score only says where an examiner opens first; it is never a finding. :citation[notebook_cell.d2d1346f-ec6d-443f-903f-24eb59aee88e]
# MAGIC
# MAGIC ## Groups A and B
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/d2d1346f-ec6d-443f-903f-24eb59aee88e/result/2
# MAGIC :::
# MAGIC
# MAGIC The final 2023 flags select 28 of 663 group-A returns (4.22%) and 12 of 337 group-B returns (3.56%) — a gap of 0.66 percentage points. The synthetic group never entered the model, so this comparison alone cannot say what caused the difference. :citation[notebook_cell.d2d1346f-ec6d-443f-903f-24eb59aee88e]
# MAGIC
# MAGIC ## Two tasks: prompting or a trained model
# MAGIC
# MAGIC :::{embed}
# MAGIC notebook-output/v1/cell/efb13038-a43e-460d-af9a-f5875606c55e/result/0
# MAGIC :::
# MAGIC
# MAGIC For cover-sheet summaries — no labelled past summaries exist — prompting a language model, checked by the examiner who opens the case against the file. For routing letters to one of three teams — 6,000 labelled past letters exist — a trained model, checked by the receiving team with mail-room spot checks. :citation[notebook_cell.efb13038-a43e-460d-af9a-f5875606c55e]
# MAGIC
# MAGIC ## Scope and limits
# MAGIC
# MAGIC The 2024 outcomes are unknown, so the list's quality cannot be measured until those examinations close; the cause of the groups A/B gap remains unknown. Every number comes from a single top-to-bottom run (seed 42, inputs pinned at versions 34 and 13) whose metrics reproduced exactly across two full runs. The exports and full written reasoning are in SUBMISSION.md.