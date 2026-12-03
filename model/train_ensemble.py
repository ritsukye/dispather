"""Train the Dispather ensemble without peeking at ANY real call, then score it on the real calls.

Usage:
    python model/train_ensemble.py DATA_DIR [TRAIN_CSV ...]

TRAIN_CSV  AI practice calls (default: synthetic/ai_calls_v1.csv + synthetic/ai_calls_v2.csv)
DATA_DIR   folder with labels_eval_v1.csv (and, offline, real_calls.csv with call_id,text)

Why this differs from compare_models.py
---------------------------------------
compare_models.py picks thresholds and the setup on real calls 50-517, whose
labels are AI-proposed and unreviewed. Here every choice is made on AI calls only:

1. Split the AI calls by template (variants of one template stay together),
   holding out 25%, three times with different seeds.
2. Turn the held-out calls into real-call form: short v1 calls get their
   responder-naming dispatcher lines ("Paramedics are on the way") removed and
   are wrapped in the label-neutral call filler from make_ai_calls_v2.py, so
   they are long like real calls and don't contain the v1 shortcut. Without
   this the held-out score rewards models that lean on the shortcut.
3. Fit the ensemble (DispatherEnsemble: the average of seven text / features /
   scoring setups) on the rest, and tune one threshold per label on the
   held-out calls. The final thresholds are the mean over the three splits.
4. Refit the ensemble on all AI calls with those thresholds and save it.

Only then are the real calls scored: 0-49 (human consensus) is the number to
report; 50-517 (AI-assisted labels) is shown separately and is less trustworthy.

Writes to DATA_DIR: dispather_ensemble.joblib, dispather_ensemble_thresholds.json,
predictions_ensemble.csv, ensemble_report.md (metrics only, no transcript text).
"""
import argparse
import os
import random
import re
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline"))
sys.path.insert(0, os.path.join(ROOT, "synthetic"))
import make_ai_calls_v2 as mk  # noqa: E402
from eval.evaluate_on_real import load_real_calls, scores  # noqa: E402
from model.dispather_model import LABELS, DispatherEnsemble, save, tune_thresholds  # noqa: E402
from train_baseline import md_table, per_label_table, ps_confusion  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
SEEDS = (0, 1, 2)
SHORT_WORDS = 150  # calls at or under this many words are treated as short v1-style calls
NAMES_RESPONDER = re.compile(r"\b(on (the|their) way|en ?route|coming|rolling|headed|sending|updating)\b", re.I)


def short_call_core(text):
    """A short call as a make_ai_calls_v2 core, without dispatcher lines that name responders."""
    lines = []
    for line in str(text).split("\n"):
        who, _, t = line.partition(":")
        t = t.strip()
        if who.strip().lower().startswith("dispatcher"):
            if not (NAMES_RESPONDER.search(t) or re.fullmatch(r"911\.?", t)):
                lines.append(("D", t))
        elif t:
            lines.append(("C", t))
    return lines


def real_call_form(df, seed=99):
    """Held-out AI calls in real-call form (see module docstring, step 2)."""
    rng = random.Random(seed)
    long_ = df[df.text.str.split().str.len() > SHORT_WORDS]
    rows = []
    for r in df[df.text.str.split().str.len() <= SHORT_WORDS].itertuples():
        y = {l: int(getattr(r, l)) for l in LABELS}
        lines = short_call_core(r.text)
        if any(s == "C" for s, _ in lines):
            rows.append({"text": mk.build({"lines": lines, "y": y}, rng, 0), **y})
    return pd.concat([long_[["text"] + LABELS], pd.DataFrame(rows)], ignore_index=True).drop_duplicates("text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("train_csv", nargs="*",
                    default=[os.path.join(ROOT, "synthetic/ai_calls_v1.csv"), os.path.join(ROOT, "synthetic/ai_calls_v2.csv")])
    a = ap.parse_args()

    train = pd.concat([pd.read_csv(p) for p in a.train_csv], ignore_index=True)
    groups = train.template.astype(str).str.split("#").str[0]

    # ---- choices on AI calls only
    ths, ho_scores = [], []
    for seed in SEEDS:
        fit_i, ho_i = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(train, groups=groups))
        ho = real_call_form(train.iloc[ho_i], seed=99 + seed)
        m = DispatherEnsemble().fit(train.iloc[fit_i].text.tolist(), train.iloc[fit_i][LABELS].values)
        proba = m.predict_proba(ho.text.tolist())
        th = tune_thresholds(ho[LABELS].values, proba)
        m.thresholds = th
        ho_scores.append(scores(ho[LABELS].values, m.predict(None, proba=proba)))
        ths.append(th)
        print(f"split {seed}: {len(ho)} held-out AI calls, micro F1 {ho_scores[-1]['micro F1']:.3f}", flush=True)
    thresholds = {l: round(float(np.mean([t[l] for t in ths])), 2) for l in LABELS}

    model = DispatherEnsemble(thresholds=thresholds).fit(train.text.tolist(), train[LABELS].values)
    model_path = os.path.join(a.data_dir, "dispather_ensemble.joblib")
    save(model, model_path)

    # ---- score on real calls (no choices from here on)
    labels = pd.read_csv(os.path.join(a.data_dir, CFG["eval_set"]["output"]))
    real = load_real_calls(a.data_dir).merge(labels, on="call_id", how="inner", validate="1:1")
    proba = model.predict_proba(real.text.tolist())
    P = model.predict(None, proba=proba)
    Y = real[LABELS].values
    test = real.source.isin(set(CFG.get("improve", {}).get("test_sources", ["consensus"]))).values

    out = real[["call_id", "source", "unsure"]].copy()
    for i, l in enumerate(LABELS):
        out[f"true_{l}"], out[f"pred_{l}"], out[f"p_{l}"] = Y[:, i], P[:, i], proba[:, i].round(3)
    out["split"] = np.where(test, "test", "other")
    out.to_csv(os.path.join(a.data_dir, "predictions_ensemble.csv"), index=False)

    summary = pd.DataFrame({
        "held-out AI calls (mean of 3 splits)": {k: np.mean([s[k] for s in ho_scores]) for k in ho_scores[0]},
        "real 0-49 (human consensus)": scores(Y[test], P[test]),
        "real 50-517 (AI-assisted labels)": scores(Y[~test], P[~test]),
    }).T
    lines = [
        "# Dispather ensemble",
        "",
        f"Trained on {len(train)} AI calls ({', '.join(os.path.basename(p) for p in a.train_csv)}). "
        "Thresholds were tuned on held-out AI calls only (3 template splits, held-out calls in real-call form). "
        "No real call was used for any choice.",
        "",
        "## Summary", "", md_table(summary, "evaluated on"), "",
        "## Per label, real calls 0-49 (the number to report)", "", md_table(per_label_table(Y[test], P[test]), "label"), "",
        "## Per label, real calls 50-517", "", md_table(per_label_table(Y[~test], P[~test]), "label"), "",
        "## Thresholds", "", md_table(pd.DataFrame({"threshold": thresholds}).T, ""), "",
        "## Police vs social services, all real calls", "", md_table(ps_confusion(Y, P), "true \\ predicted"), "",
        "Caveats: only 50 calls have human-consensus labels, so differences of a few points are noise; "
        "general_update has no positives in calls 0-49.",
    ]
    report = os.path.join(a.data_dir, "ensemble_report.md")
    open(report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {report}, {model_path}")


if __name__ == "__main__":
    main()
