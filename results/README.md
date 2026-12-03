# Results

Summary results only: metrics, tables and figures. No transcripts, reference labels,
per-call predictions or trained models are stored here (those stay in the git-ignored `data/` folder).

## `final_eval_v1/`: frozen v0 model on the 518 real calls (no retraining)
- `results.md`, `paper_results.md`: write-up of the four settings (synthetic random split, synthetic grouped split, calls 0-49, all 518)
- `metrics_summary.csv`, `per_label_metrics.csv`, `confusion_matrices.csv`
- `figures/`: fig1-fig5 (PNG + PDF)
- `svd/`: truncated SVD (LSA) experiment
- `adaptation/`: EM prior correction and self-training (negative result)

## `synthetic_dev_v1/`: synthetic-only development suite
- `manifest.json`: cleaning rules, groups, folds, input hashes
- `ablation_table.md/.csv`: one change at a time vs the baseline (grouped 5-fold CV, 3 seeds)
- `combined_table.md/.csv`, `frozen_spec.json`: the stacked winning changes and the frozen spec
- `learning_curves.*`: 20-100% of training template groups
- `real_exploratory/frozen_real_scores.csv`: the frozen spec scored once on the real calls.
  Exploratory: these calls have been inspected and scored before.

Calls 0-49 are consensus labels from two first-pass annotations (Sarah: manual; Divya:
AI-assisted human annotation). Calls 50-517 are AI-assisted and human-reviewed.
Code: `eval/final_evaluation.py`, `eval/make_figures.py`, `eval/svd_experiment.py`,
`eval/unlabeled_adaptation.py`, `eval/synthetic_dev/`.
