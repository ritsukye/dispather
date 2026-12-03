"""Label new call transcripts with a saved Dispather model.

Usage:
    python model/predict.py MODEL.joblib "Caller: there's smoke coming from my neighbor's garage"
    python model/predict.py MODEL.joblib --csv calls.csv [--out labelled.csv]

With --csv the file needs a `text` column; the output adds one 0/1 column and
one probability column per label, plus `labels` (general_update if nothing fires).
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.dispather_model import load  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("text", nargs="?")
    ap.add_argument("--csv")
    ap.add_argument("--out")
    a = ap.parse_args()
    m = load(a.model)
    if a.csv:
        df = pd.read_csv(a.csv)
        texts = df["text"].astype(str).tolist()
        proba = m.predict_proba(texts)
        P = m.predict(None, proba=proba)
        for i, l in enumerate(m.labels):
            df[l], df[f"p_{l}"] = P[:, i], proba[:, i].round(3)
        df["labels"] = [";".join(n) for n in m.label_names(texts)]
        out = a.out or os.path.splitext(a.csv)[0] + "_labelled.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {out}")
    elif a.text:
        proba = m.predict_proba([a.text])[0]
        for l, p in zip(m.labels, proba):
            print(f"{l:16s} {p:.2f}  (threshold {m.thresholds[l]:.2f}){'  <-' if p >= m.thresholds[l] else ''}")
        print("labels:", ", ".join(m.label_names([a.text])[0]))
    else:
        ap.error("give a transcript or --csv")


if __name__ == "__main__":
    main()
