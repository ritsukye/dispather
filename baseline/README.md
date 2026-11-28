# Dispather baseline classifier (v0)

TF-IDF (word 1-2 grams) + one-vs-rest logistic regression that tags a call
transcript with every responder group it matters to:
police, social_services, fire, medical, traffic, general_update.

    pip install scikit-learn pandas
    python3 make_synthetic_data.py synthetic_transcripts.csv 2000
    python3 train_baseline.py synthetic_transcripts.csv baseline_report.md

To use real data, give `train_baseline.py` a CSV with a `text` column and one
0/1 column per label (add a `group` of near-duplicate calls as `template` if
you have one, so related calls don't straddle train and test).

Guesses to revisit:
- The six labels come from the plan's wording ("road closures" -> traffic).
- All data is synthetic, written from ~120 sentence templates. The labels on
  ambiguous calls (who gets police vs social services) are my judgement, not
  a dispatch protocol.
- Decision threshold is 0.5 for every label, not tuned.
- See baseline_report.md for results.

Note (2026-11-28): re-running on scikit-learn 1.8 gives slightly different
grouped-CV numbers than the committed report (e.g. police F1 0.23 vs 0.41)
because GroupKFold assigns groups to folds differently across versions.
Section A is unchanged; overall micro F1 stays about 0.55.
