"""Does a new batch of AI practice calls help? Compare training sets with one fixed setup.

Usage:
    python model/compare_training_sets.py DATA_DIR NAME=CSV[+CSV...] [NAME=...] [--setup full/word+char/whole]

Example:
    python model/compare_training_sets.py DATA_DIR v1=synthetic/ai_calls_v1.csv \
        v1+v2=synthetic/ai_calls_v1.csv+synthetic/ai_calls_v2.csv

Each training set is trained with the same setup (default: the v1 model's
chosen setup), thresholds are tuned on the dev calls (50-517) exactly like
compare_models.py, and the test calls (human consensus 0-49) are only scored.
Reports micro/macro F1 and per-label F1, with a focus on police vs social
services. Writes DATA_DIR/training_set_comparison.md.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, precision_score, recall_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline"))
from eval.evaluate_on_real import load_real_calls  # noqa: E402
from model.dispather_model import LABELS, DispatherModel, tune_thresholds  # noqa: E402
from train_baseline import md_table, ps_confusion  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("sets", nargs="+", help="NAME=CSV or NAME=CSV+CSV")
    ap.add_argument("--setup", default="full/word+char/whole", help="text/features/scoring")
    a = ap.parse_args()
    text, feats, scoring = a.setup.split("/")
    cfg = {"text": text, "features": feats, "scoring": scoring}

    labels = pd.read_csv(os.path.join(a.data_dir, CFG["eval_set"]["output"]))
    real = load_real_calls(a.data_dir).merge(labels, on="call_id", how="inner", validate="1:1")
    test = real.source.isin(set(CFG.get("improve", {}).get("test_sources", ["consensus"]))).values
    dev = ~test
    Y = real[LABELS].values

    rows, label_rows, confusions = [], [], []
    for spec in a.sets:
        name, paths = spec.split("=", 1)
        train = pd.concat([pd.read_csv(p if os.path.exists(p) else os.path.join(ROOT, p))
                           for p in paths.split("+")], ignore_index=True)
        m = DispatherModel(cfg).fit(train["text"].tolist(), train[LABELS].values)
        proba = m.predict_proba(real["text"].tolist())
        m.thresholds = tune_thresholds(Y[dev], proba[dev])
        P = m.predict(None, proba=proba)
        rows.append({"training set": name, "AI calls": len(train),
                     "dev micro F1": f1_score(Y[dev], P[dev], average="micro", zero_division=0),
                     "dev macro F1": f1_score(Y[dev], P[dev], average="macro", zero_division=0),
                     "test micro F1": f1_score(Y[test], P[test], average="micro", zero_division=0),
                     "test macro F1": f1_score(Y[test], P[test], average="macro", zero_division=0)})
        for split, mask in (("dev", dev), ("test", test)):
            for i, l in enumerate(LABELS):
                if l not in ("police", "social_services"):
                    continue
                label_rows.append({"training set": name, "split": split, "label": l,
                                   "precision": precision_score(Y[mask, i], P[mask, i], zero_division=0),
                                   "recall": recall_score(Y[mask, i], P[mask, i], zero_division=0),
                                   "F1": f1_score(Y[mask, i], P[mask, i], zero_division=0),
                                   "threshold": m.thresholds[l]})
        confusions.append((name, ps_confusion(Y, P)))
        print(f"{name:20s} {rows[-1]}")

    lines = ["# Training set comparison", "",
             f"Setup `{a.setup}` for every training set. Thresholds tuned on {dev.sum()} dev calls; "
             f"{test.sum()} test calls (human consensus) only scored.", "",
             "## Overall", "", md_table(pd.DataFrame(rows).set_index("training set"), "training set"), "",
             "## Police and social services", "",
             md_table(pd.DataFrame(label_rows).set_index("training set"), "training set"), ""]
    for name, conf in confusions:
        lines += [f"## Police vs social services, all real calls: {name}", "", md_table(conf, "true \\ predicted"), ""]
    lines += ["The test set is 50 calls (9 with social services), so a few points of difference there is noise; "
              "dev labels are AI-assisted and mostly unreviewed."]
    out = os.path.join(a.data_dir, "training_set_comparison.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
