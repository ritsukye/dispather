"""Train on a (synthetic) training CSV, then test on the hand-labelled real calls.

Usage:
    python eval/evaluate_on_real.py TRAIN_CSV DATA_DIR [REPORT_MD] [--name NAME]

TRAIN_CSV  a CSV with `text` and one 0/1 column per label (for example
           baseline/synthetic_transcripts.csv or DATA_DIR/ai_calls_v1.csv).
DATA_DIR   the Drive data folder holding labels_eval_v1.csv
           (made by eval/build_eval_set.py).

The real transcripts are loaded from Hugging Face at the revision pinned in
config.yaml, so call_id (row number) lines up with the labels. To run offline,
put a real_calls.csv with `call_id,text` in DATA_DIR and it is used instead.

The real calls are ONLY used for testing here: nothing is fitted or tuned on them.
Writes the report (metrics only, no transcript text) and
DATA_DIR/predictions_<NAME>.csv for error analysis.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score, hamming_loss

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline"))
from train_baseline import THRESHOLD, build, md_table, per_label_table, ps_confusion  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
LABELS = CFG["labels"]


def load_real_calls(data_dir):
    """DataFrame call_id, text for the 518 real calls."""
    local = os.path.join(data_dir, "real_calls.csv")
    if os.path.exists(local):
        return pd.read_csv(local)[["call_id", "text"]]
    from datasets import load_dataset
    from labeling.labeler import call_text
    rc = CFG["datasets"]["real_calls"]
    msgs = load_dataset(rc["hf_name"], revision=rc["revision"], split="train")["messages"]
    return pd.DataFrame({"call_id": range(len(msgs)), "text": [call_text(m) for m in msgs]})


def scores(Y, P):
    return {"micro F1": f1_score(Y, P, average="micro", zero_division=0),
            "macro F1": f1_score(Y, P, average="macro", zero_division=0),
            "exact match": float(np.mean((Y == P).all(1))),
            "Hamming loss": hamming_loss(Y, P)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train_csv")
    ap.add_argument("data_dir")
    ap.add_argument("report", nargs="?", default=None)
    ap.add_argument("--name", default=None, help="short name for this run, used in file names")
    a = ap.parse_args()
    name = a.name or os.path.splitext(os.path.basename(a.train_csv))[0]
    report = a.report or os.path.join(a.data_dir, f"real_eval_{name}.md")

    train = pd.read_csv(a.train_csv)
    labels = pd.read_csv(os.path.join(a.data_dir, CFG["eval_set"]["output"]))
    real = load_real_calls(a.data_dir).merge(labels, on="call_id", how="inner", validate="1:1")
    if len(real) != CFG["eval_set"]["n_calls"]:
        raise SystemExit(f"Only {len(real)} real calls matched the labels; expected {CFG['eval_set']['n_calls']}")

    missing = [l for l in LABELS if train[l].nunique() < 2]
    if missing:
        raise SystemExit(f"Training data has only one class for {missing}; every label needs positives and negatives")
    model = build().fit(train["text"].values, train[LABELS].values)
    proba = model.predict_proba(real["text"].values)
    P = (proba >= THRESHOLD).astype(int)
    Y = real[LABELS].values

    out = real[["call_id", "source", "unsure"]].copy()
    for i, l in enumerate(LABELS):
        out[f"true_{l}"], out[f"pred_{l}"], out[f"p_{l}"] = Y[:, i], P[:, i], proba[:, i].round(3)
    pred_path = os.path.join(a.data_dir, f"predictions_{name}.csv")
    out.to_csv(pred_path, index=False)

    # Subsets: the 50 human-consensus calls are the most trusted labels.
    subsets = {"all real calls": np.ones(len(real), bool),
               "human consensus (0-49)": (real.source == "consensus").values,
               "not marked unsure": (real.unsure == 0).values}
    for s in real.source.unique():
        if s != "consensus":
            subsets[f"labelled by {s}"] = (real.source == s).values
    summary = pd.DataFrame({k: {**scores(Y[m], P[m]), "calls": int(m.sum())} for k, m in subsets.items()}).T
    summary["calls"] = summary["calls"].astype(int).astype(str)

    counts = pd.DataFrame({"true": Y.sum(0), "predicted": P.sum(0)}, index=LABELS).T

    p, s = LABELS.index("police"), LABELS.index("social_services")
    social = Y[:, s] == 1
    lines = [
        f"# Real-call evaluation: trained on `{os.path.basename(a.train_csv)}`",
        "",
        f"Trained on {len(train)} calls from `{a.train_csv}`. Tested on {len(real)} hand-labelled real calls "
        f"(`{CFG['eval_set']['output']}`). Threshold {THRESHOLD} for every label, not tuned.",
        "",
        "## Summary", "", md_table(summary, "test subset"), "",
        "## Per label, all real calls", "", md_table(per_label_table(Y, P), "label"), "",
        "## Per label, human consensus calls only (0-49)", "",
        md_table(per_label_table(Y[subsets['human consensus (0-49)']], P[subsets['human consensus (0-49)']]), "label"), "",
        "## How often each label is used", "", md_table(counts, ""), "",
        "## Police vs social services", "",
        "Rows are the true police/social combination, columns are what the model predicted.", "",
        md_table(ps_confusion(Y, P), "true \\ predicted"), "",
        f"- Calls needing social services where the model missed it: {int((social & (P[:, s] == 0)).sum())} of {int(social.sum())}",
        f"- Social-services-only calls the model also sent police to: "
        f"{int((social & (Y[:, p] == 0) & (P[:, p] == 1)).sum())} of {int((social & (Y[:, p] == 0)).sum())}",
        "",
        f"Per-call predictions and probabilities: `{os.path.basename(pred_path)}` in the data folder.",
    ]
    open(report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {report} and {pred_path}")


if __name__ == "__main__":
    main()
