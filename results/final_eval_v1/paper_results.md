# Dispather: final evaluation results (for the paper)

*Generated 2026-12-03 from `data/final_eval_v1/results/`. All numbers below are read from the result CSVs.*

## 1. Evaluation data

The external test set is the 518 public 911 transcripts in `spikecodes/911-call-transcripts`
(pinned revision in `config.yaml`; call_id = row number). Every call has a six-category multilabel
target (police, social services, fire, medical, traffic, general update) under labeling guide v1;
an empty label set is allowed (12 calls). A separate `uncertain` flag (193 calls) records annotation
uncertainty and is **not** a classification target.

| Calls | Annotation method | Review |
|---|---|---|
| 0–49 (n=50) | Consensus of two first-pass annotations (Sarah: manual; Divya: AI-assisted human annotation), disagreements resolved together | Per-call (consensus) |
| 50–517 (n=468) | **AI-assisted**: a large language model (Claude) proposed labels from the transcript, GUIDE v1 and the consensus examples; a second model (ChatGPT) cross-checked them independently from redacted transcripts; the 80 disagreements were reconciled against the transcript and consensus rules | **Human-reviewed**: approved at the batch level by a project member (Divya) on 2026-12-03, with no revisions |

The 468 calls in 50–517 were **AI-assisted and human-reviewed, not independently manually annotated**,
and inter-annotator agreement could only be measured on calls 0–49. We therefore treat the 50
consensus calls as the most trustworthy result and report 50–517 separately where it matters.
Model predictions were never used to make or check any label.

**Note on the 518 calls:** many models have been scored on them, their text was used in adaptation experiments and their errors were inspected, so they are an *external development/evaluation set*, not a pristine untouched test set. Results on them are exploratory external evidence.

## 2. Model under test

**v0**: TF-IDF word 1–2 grams + one-vs-rest logistic regression (C=4, balanced class weights),
one fixed threshold of 0.5 per category (`baseline/train_baseline.py`). It is trained only on 2,000
template-generated synthetic transcripts. The model has no saved artifact, so it was pinned by fitting
`build()` once on all 2,000 synthetic calls with unchanged settings (the same full-data model as the
baseline report) and then frozen (`v0_model.joblib`). **No retraining or tuning on any real call.**

## 3. Results across the four evaluation settings (Table 1, Fig. 1)

Table 1. v0, all settings. Real-call rows show 95% bootstrap CIs (1,000 resamples) in brackets.
† General update has no positives in calls 0–49, so macro F1 there is shown over all six
categories and, in parentheses, over the five categories present.

| Setting | n | Exact match | Hamming loss | Micro F1 | Macro F1 |
|---|---|---|---|---|---|
| Synthetic random split | 400 | 1.000 | 0.000 | 1.000 | 1.000 |
| Synthetic grouped split | 2000 | 0.193 | 0.173 | 0.546 | 0.548 |
| Real 0–49 (consensus) | 50 | 0.140 [0.06, 0.24] | 0.280 | 0.288 [0.19, 0.39] | 0.220 (0.264†) |
| Real 0–517 (all) | 518 | 0.093 [0.07, 0.12] | 0.289 | 0.246 [0.21, 0.28] | 0.212 |
| Real 50–517 (AI-assisted, reviewed) | 468 | 0.088 [0.06, 0.11] | 0.290 | 0.242 [0.21, 0.28] | 0.210 |

Table 2. Per-category F1 across settings (Fig. 2).

| Category | Synthetic random split | Synthetic grouped split | Real 0–49 (consensus) | Real 0–517 (all) |
|---|---|---|---|---|
| Police | 1.00 | 0.41 | 0.43 | 0.37 |
| Social services | 1.00 | 0.77 | 0.43 | 0.32 |
| Fire | 1.00 | 0.61 | 0.46 | 0.40 |
| Medical | 1.00 | 0.18 | 0.00 | 0.02 |
| Traffic | 1.00 | 0.70 | 0.00 | 0.16 |
| General update | 1.00 | 0.61 | 0.00 | 0.00 |

## 4. Per-category results on the external data

Table 3. Real calls 0–49 (human consensus).

| Category | Precision | Recall | F1 | Support | Predicted + |
|---|---|---|---|---|---|
| Police | 1.00 | 0.28 | 0.43 | 40 | 11 |
| Social services | 0.60 | 0.33 | 0.43 | 9 | 5 |
| Fire | 1.00 | 0.30 | 0.46 | 10 | 3 |
| Medical | 0.00 | 0.00 | 0.00 | 37 | 0 |
| Traffic | 0.00 | 0.00 | 0.00 | 3 | 0 |
| General update | 0.00 | 0.00 | 0.00 | 0 | 0 |

Table 4. Real calls 0–517 (all 518).

| Category | Precision | Recall | F1 | Support | Predicted + |
|---|---|---|---|---|---|
| Police | 0.98 | 0.23 | 0.37 | 374 | 88 |
| Social services | 0.38 | 0.28 | 0.32 | 108 | 78 |
| Fire | 0.92 | 0.25 | 0.40 | 91 | 25 |
| Medical | 1.00 | 0.01 | 0.02 | 361 | 4 |
| Traffic | 0.80 | 0.09 | 0.16 | 46 | 5 |
| General update | 0.00 | 0.00 | 0.00 | 12 | 1 |

Table 5. Multilabel confusion matrices, real calls 0–517 (Fig. 4).

| Category | TN | FP | FN | TP |
|---|---|---|---|---|
| Police | 142 | 2 | 288 | 86 |
| Social services | 362 | 48 | 78 | 30 |
| Fire | 425 | 2 | 68 | 23 |
| Medical | 157 | 0 | 357 | 4 |
| Traffic | 471 | 1 | 42 | 4 |
| General update | 505 | 1 | 12 | 0 |

Per-category tables and confusion matrices for every setting are in `per_label_metrics.csv` and
`confusion_matrices.csv`.

## 5. Analysis

**Synthetic scores overstate real performance.** On a random 80/20 split of the synthetic data
v0 is perfect (micro F1 1.000, exact match 1.000). The same sentence templates appear in training
and test, so this measures memorization, not generalization. Holding out whole templates
(5-fold grouped split) drops micro F1 to 0.546 and exact match to 0.192. On real calls it falls
further, to 0.288 on the 50 consensus calls and 0.246 on all 518, with exact match 0.093.
Each step away from the training distribution roughly halves performance.

**The failure is recall, not precision** (Fig. 3, Table 4). On the 518 real calls v0 is rarely wrong
when it predicts a category (precision 0.98 police, 0.92 fire, 1.00 medical) but misses most true
cases (recall 0.23 police, 0.25 fire, 0.01 medical). It predicts no category at all for 339 of 518
calls (65%) and averages 0.39 predicted labels per call against 1.92 true labels. Medical, the
second most common need (361 calls), is almost never predicted: its median predicted probability on
truly medical calls is 0.07, far below the 0.5 threshold. Social services is the only category with
low precision (0.38): the model confuses social-services language with police situations.

**Why.** The training transcripts are short template sentences (median 21 words), while real calls
are long, noisy dialogues (median 422 words) with dispatcher questions, filler and garbled speech.
TF-IDF features from a long call dilute the few informative phrases, so the logistic outputs stay
far below a threshold of 0.5 that was never calibrated on real data. Rare categories (traffic 46,
general update 12) fare worst. General update needs a caller to refer back to an earlier call,
which the templates express very differently.

**50 vs 518 calls.** The two real-call estimates agree within uncertainty: micro F1 0.288
(95% CI 0.19–0.39) vs 0.246 (0.21–0.28). The 518-call estimate is about three times tighter, which
is the main reason to report it. The AI-assisted, human-reviewed calls 50–517 give 0.242, close to
the consensus subset. The result is also insensitive to annotation uncertainty: micro F1 is 0.252
on the 325 calls not flagged uncertain and 0.239 on the 193 flagged ones.

**Supplementary: models trained on AI-written practice calls** (Table 6, Fig. 5). Later models
trained on 2,421 longer AI-written calls, with cutoffs tuned only on held-out AI calls (never real
calls), were frozen and scored on the same labels. They reach micro F1 0.70–0.72 on all 518 calls and
0.74–0.79 on the consensus calls, which suggests the gap is mainly a training-data mismatch rather
than a limit of linear models. These are a different model family from v0 and are reported only as
context; v0 is the model of record for this evaluation.

Table 6. Frozen models on real calls (micro F1 with 95% bootstrap CI).

| Model | Training data | Real 0–49 micro F1 | Real 0–49 macro F1† | Real 0–517 micro F1 | Real 0–517 macro F1 | Real 0–517 exact match |
|---|---|---|---|---|---|---|
| v0 (primary) | 2,000 template synthetic calls; cutoff 0.5 | 0.288 [0.19, 0.39] | 0.264 | 0.246 [0.21, 0.28] | 0.212 | 0.093 |
| Ensemble (LR) | 2,421 AI-written calls; 7 LR setups averaged; cutoffs from held-out AI calls | 0.739 [0.68, 0.79] | 0.685 | 0.702 [0.68, 0.72] | 0.571 | 0.255 |
| Ensemble (LR + SVM, cost) | same + 4 calibrated linear SVMs; Bayes minimum-risk cutoffs | 0.789 [0.74, 0.84] | 0.712 | 0.725 [0.70, 0.74] | 0.580 | 0.245 |

## 6. Limitations

- Only 50 calls have per-call consensus labels from two annotators (one manual, one AI-assisted). The other 468 are AI-assisted with a
  single batch-level human review, so systematic AI labeling errors could remain. Two models
  agreeing (382 of 468 calls) isn't independent verification.
- One fixed threshold (0.5) for all categories, as specified for v0. Per-category thresholds
  would change the precision-recall balance (see the supplementary models).
- The test set is public, so some incidents are widely known. Transcripts are machine-transcribed,
  and some rows compile several calls.
- The v0 synthetic-split numbers depend on the scikit-learn version (GroupKFold fold assignment);
  these were computed with the version recorded in `results.md` and match `baseline/baseline_report.md`.

## Figures

- `figures/fig1_headline_metrics` (.png/.pdf): micro F1, macro F1 and exact match across the four settings
- `figures/fig2_per_category_f1_heatmap`: per-category F1 by setting
- `figures/fig3_precision_recall_real518`: precision vs recall per category, real calls (n=518)
- `figures/fig4_confusion_matrices_real518`: per-category confusion matrices, real calls (n=518)
- `figures/fig5_supplementary_models`: v0 vs the frozen improved models, micro F1 with 95% CI
