"""Step 6 of the plan: try model fixes and pick the best one without peeking at the test calls.

Usage:
    python model/compare_models.py TRAIN_CSV DATA_DIR [--quick]

TRAIN_CSV  AI practice calls (`text` + one 0/1 column per label), e.g.
           DATA_DIR/ai_calls_v1.csv or synthetic/ai_calls_v1.csv
DATA_DIR   the Drive data folder with labels_eval_v1.csv (and, offline,
           real_calls.csv with call_id,text)

How the 518 real calls are split (set under `improve` in config.yaml):
    dev   calls labelled by AI-assisted passes (50-517). Used to pick the
          threshold for each label and to choose the best setup.
    test  the human-consensus calls (0-49). Never used for any choice; this
          is the number to report.

Every setup is trained on the AI calls only; the real calls are never trained on.

Writes to DATA_DIR:
    model_comparison.md                 every setup, dev and test scores
    predictions_model_v1.csv            per-call results of the chosen setup
    dispather_model_v1.joblib           the chosen model, refit on all AI calls
    dispather_model_v1_thresholds.json  its settings and per-label thresholds
"""
import argparse
import itertools
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline"))
from eval.evaluate_on_real import load_real_calls, scores  # noqa: E402
from model.dispather_model import LABELS, DispatherModel, save, tune_thresholds  # noqa: E402
from train_baseline import md_table, per_label_table, ps_confusion  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
IMP = CFG.get("improve", {})

GRID = {"text": ["full", "caller_only"],
        "features": ["word", "word+char"],
        "scoring": ["whole", "chunks"]}
QUICK = [{"text": "full", "features": "word", "scoring": "whole"},
         {"text": "caller_only", "features": "word", "scoring": "chunks"}]


def setup_name(c):
    return f"{c['text']} / {c['features']} / {c['scoring']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_csv")
    ap.add_argument("data_dir")
    ap.add_argument("--quick", action="store_true", help="only v0 and one new setup (for a fast check)")
    a = ap.parse_args()

    train = pd.read_csv(a.train_csv)
    labels = pd.read_csv(os.path.join(a.data_dir, CFG["eval_set"]["output"]))
    real = load_real_calls(a.data_dir).merge(labels, on="call_id", how="inner", validate="1:1")
    if len(real) != CFG["eval_set"]["n_calls"]:
        raise SystemExit(f"Only {len(real)} real calls matched the labels; expected {CFG['eval_set']['n_calls']}")

    test_sources = set(IMP.get("test_sources", ["consensus"]))
    is_test = real.source.isin(test_sources).values
    dev, test = ~is_test, is_test
    Y = real[LABELS].values
    print(f"Train: {len(train)} AI calls. Dev: {dev.sum()} real calls. Test: {test.sum()} real calls "
          f"(sources {sorted(test_sources)}).")

    setups = QUICK if a.quick else [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    rows, kept = [], {}
    for c in setups:
        t0 = time.time()
        m = DispatherModel(c).fit(train["text"].tolist(), train[LABELS].values)
        proba = m.predict_proba(real["text"].tolist())
        at05 = (proba >= 0.5).astype(int)
        m.thresholds = tune_thresholds(Y[dev], proba[dev])
        tuned = m.predict(None, proba=proba)
        name = setup_name(c)
        rows.append({"setup": name,
                     "dev micro F1 @0.5": f1_score(Y[dev], at05[dev], average="micro", zero_division=0),
                     "dev micro F1 tuned": f1_score(Y[dev], tuned[dev], average="micro", zero_division=0),
                     "dev macro F1 tuned": f1_score(Y[dev], tuned[dev], average="macro", zero_division=0),
                     "test micro F1 @0.5": f1_score(Y[test], at05[test], average="micro", zero_division=0),
                     "test micro F1 tuned": f1_score(Y[test], tuned[test], average="micro", zero_division=0),
                     "test macro F1 tuned": f1_score(Y[test], tuned[test], average="macro", zero_division=0)})
        kept[name] = (c, m, proba, tuned)
        print(f"  {name:40s} dev tuned {rows[-1]['dev micro F1 tuned']:.3f}  ({time.time() - t0:.0f}s)")

    table = pd.DataFrame(rows).set_index("setup")
    # Choose on dev only (macro breaks ties so rare labels count).
    best = table.sort_values(["dev micro F1 tuned", "dev macro F1 tuned"], ascending=False).index[0]
    v0 = setup_name({"text": "full", "features": "word", "scoring": "whole"})
    c, m, proba, P = kept[best]

    out = real[["call_id", "source", "unsure"]].copy()
    for i, l in enumerate(LABELS):
        out[f"true_{l}"], out[f"pred_{l}"], out[f"p_{l}"] = Y[:, i], P[:, i], proba[:, i].round(3)
    out["split"] = np.where(test, "test", "dev")
    out.to_csv(os.path.join(a.data_dir, "predictions_model_v1.csv"), index=False)

    # The saved model is the chosen setup with its dev-tuned thresholds (already fit on all AI calls).
    model_path = os.path.join(a.data_dir, "dispather_model_v1.joblib")
    save(m, model_path)

    th = pd.DataFrame({"threshold": m.thresholds}).T
    summary = pd.DataFrame({
        "v0 @0.5": {**scores(Y[test], (kept[v0][2][test] >= 0.5).astype(int)), "calls": int(test.sum())},
        "v1 (chosen) tuned": {**scores(Y[test], P[test]), "calls": int(test.sum())}}).T
    summary["calls"] = summary["calls"].astype(int).astype(str)

    lines = [
        "# Model comparison (plan step 6)",
        "",
        f"Trained on {len(train)} AI calls from `{os.path.basename(a.train_csv)}`. "
        f"Real calls: {dev.sum()} dev (thresholds and setup chosen here), {test.sum()} test "
        f"(human consensus, never used for any choice).",
        "",
        "Setups are `text / features / scoring`; see `model/dispather_model.py`. "
        "`@0.5` uses 0.5 for every label like v0; `tuned` uses one threshold per label picked on dev.",
        "",
        "## All setups", "", md_table(table.sort_values("dev micro F1 tuned", ascending=False), "setup"), "",
        f"**Chosen on dev: `{best}`.** v0 is `{v0}` at 0.5.", "",
        "## Test calls: v0 vs chosen", "", md_table(summary, "model"), "",
        "## Chosen setup per label, test calls", "", md_table(per_label_table(Y[test], P[test]), "label"), "",
        "## Chosen setup per label, dev calls", "",
        "Optimistic: the thresholds were picked on these calls.", "",
        md_table(per_label_table(Y[dev], P[dev]), "label"), "",
        "## Thresholds (picked on dev)", "", md_table(th, ""), "",
        "## Police vs social services, all real calls", "",
        md_table(ps_confusion(Y, P), "true \\ predicted"), "",
        "Caveats: the dev labels for calls 50-517 are AI-assisted and mostly unreviewed, and the test set is "
        "only 50 calls, so a difference of a few points between setups is noise.",
        "",
        "Files: `predictions_model_v1.csv` (per call, with a dev/test column), `dispather_model_v1.joblib`, "
        "`dispather_model_v1_thresholds.json`.",
    ]
    report = os.path.join(a.data_dir, "model_comparison.md")
    open(report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {report}, {model_path}")


if __name__ == "__main__":
    main()
