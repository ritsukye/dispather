"""Final evaluation of the v0 multilabel logistic regression model (no retraining or tuning on real calls).

Usage:
    python eval/final_evaluation.py LABELS_CSV REAL_CALLS_CSV OUT_DIR [--extra NAME=MODEL.joblib ...]

LABELS_CSV      consolidated labels (eval_labels_final_518.csv): call_id, six 0/1 labels, `uncertain`, `source`
REAL_CALLS_CSV  call_id,text for the 518 real calls (same text format as labeling.labeler.call_text)

The v0 model is the TF-IDF + one-vs-rest logistic regression from baseline/train_baseline.py
(`build()`, threshold 0.5). It has no saved artifact, so it is pinned by fitting `build()` ONCE on
all 2,000 synthetic calls with unchanged settings (the same full-data model as the baseline
report), saving it, and only scoring real calls with it. Nothing is fit or tuned on real calls.

Settings compared (same metrics for each):
    synthetic random split   80/20 split, random_state=0 (as baseline_report section A)
    synthetic grouped split  5-fold GroupKFold by template (as baseline_report section B)
    real calls 0-49          human consensus labels
    real calls 0-517         all 518 consolidated labels
    (also reported: real 50-517, the AI-assisted human-reviewed part)

--extra adds supplementary frozen models (e.g. later AI-call ensembles) scored on the real sets only.

Writes to OUT_DIR: metrics_summary.csv, per_label_metrics.csv, confusion_matrices.csv,
predictions_v0_real.csv (predictions only, kept apart from the labels), v0_model.joblib, results.md.
"""
import argparse
import os
import sys

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import f1_score, hamming_loss, multilabel_confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline"))
from train_baseline import LABELS, THRESHOLD, build  # noqa: E402

N_BOOT, SEED = 1000, 0


def metrics(Y, P):
    present = Y.sum(0) > 0
    return {"n": len(Y), "exact_match": float(np.mean((Y == P).all(1))), "hamming_loss": float(hamming_loss(Y, P)),
            "micro_f1": f1_score(Y, P, average="micro", zero_division=0),
            "macro_f1": f1_score(Y, P, average="macro", zero_division=0),
            "macro_f1_present": f1_score(Y[:, present], P[:, present], average="macro", zero_division=0),
            "labels_present": int(present.sum())}


def boot_ci(Y, P, rng):
    stats = {"exact_match": [], "micro_f1": [], "macro_f1_present": []}
    n = len(Y)
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        m = metrics(Y[i], P[i])
        for k in stats:
            stats[k].append(m[k])
    return {f"{k}_ci": (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in stats.items()}


def per_label(Y, P, setting):
    p, r, f, s = precision_recall_fscore_support(Y, P, zero_division=0)
    return pd.DataFrame({"setting": setting, "label": LABELS, "precision": p, "recall": r, "f1": f,
                         "support": s, "predicted_positive": P.sum(0)})


def confusion(Y, P, setting):
    cm = multilabel_confusion_matrix(Y, P)
    return pd.DataFrame([{"setting": setting, "label": l, "TN": int(c[0, 0]), "FP": int(c[0, 1]),
                          "FN": int(c[1, 0]), "TP": int(c[1, 1])} for l, c in zip(LABELS, cm)])


def md(df, floatfmt=".3f"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(format(v, floatfmt) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels_csv")
    ap.add_argument("real_calls_csv")
    ap.add_argument("out_dir")
    ap.add_argument("--extra", nargs="*", default=[], help="NAME=MODEL.joblib (supplementary, real sets only)")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    syn = pd.read_csv(os.path.join(ROOT, "baseline", "synthetic_transcripts.csv"))
    Xs, Ys, gs = syn["text"].to_numpy(dtype=object), syn[LABELS].values, syn["template"].values
    labels = pd.read_csv(a.labels_csv)
    real = pd.read_csv(a.real_calls_csv)[["call_id", "text"]].merge(labels, on="call_id", validate="1:1")
    assert len(real) == 518 and sorted(real.call_id) == list(range(518))
    Yr = real[LABELS].values
    sets = {"real calls 0-49 (consensus)": (real.call_id < 50).values,
            "real calls 0-517 (all)": np.ones(len(real), bool),
            "real calls 50-517 (AI-assisted, reviewed)": (real.call_id >= 50).values}

    summary, plabel, conf = [], [], []

    # 1) synthetic random split
    Xtr, Xte, Ytr, Yte = train_test_split(Xs, Ys, test_size=0.2, random_state=0)
    P = (build().fit(Xtr, Ytr).predict_proba(Xte) >= THRESHOLD).astype(int)
    name = "synthetic random split (80/20)"
    summary.append({"model": "v0", "setting": name, **metrics(Yte, P)})
    plabel.append(per_label(Yte, P, name)); conf.append(confusion(Yte, P, name))

    # 2) synthetic grouped split
    Pg = np.zeros_like(Ys)
    for tr, te in GroupKFold(n_splits=5).split(Xs, Ys, gs):
        Pg[te] = (build().fit(Xs[tr], Ys[tr]).predict_proba(Xs[te]) >= THRESHOLD).astype(int)
    name = "synthetic grouped split (5-fold by template)"
    summary.append({"model": "v0", "setting": name, **metrics(Ys, Pg)})
    plabel.append(per_label(Ys, Pg, name)); conf.append(confusion(Ys, Pg, name))

    # 3-4) frozen v0 on real calls
    v0 = build().fit(Xs, Ys)
    joblib.dump(v0, os.path.join(a.out_dir, "v0_model.joblib"))
    proba = v0.predict_proba(real["text"].tolist())
    Pr = (proba >= THRESHOLD).astype(int)
    for name, m in sets.items():
        summary.append({"model": "v0", "setting": name, **metrics(Yr[m], Pr[m]), **boot_ci(Yr[m], Pr[m], rng)})
        plabel.append(per_label(Yr[m], Pr[m], name)); conf.append(confusion(Yr[m], Pr[m], name))
    pred = real[["call_id"]].copy()
    for i, l in enumerate(LABELS):
        pred[f"pred_{l}"], pred[f"p_{l}"] = Pr[:, i], proba[:, i].round(4)
    pred.to_csv(os.path.join(a.out_dir, "predictions_v0_real.csv"), index=False)

    # supplementary frozen models (real sets only)
    if a.extra:
        from model.dispather_model import load
        for spec in a.extra:
            mname, path = spec.split("=", 1)
            mm = load(path)
            Pe = mm.predict(real["text"].tolist())
            for name, m in sets.items():
                summary.append({"model": mname, "setting": name, **metrics(Yr[m], Pe[m]), **boot_ci(Yr[m], Pe[m], rng)})
                plabel.append(per_label(Yr[m], Pe[m], name).assign(model=mname)); conf.append(confusion(Yr[m], Pe[m], name).assign(model=mname))

    S = pd.DataFrame(summary)
    PL = pd.concat(plabel, ignore_index=True)
    PL["model"] = PL.get("model", pd.Series(index=PL.index, dtype=object)).fillna("v0")
    C = pd.concat(conf, ignore_index=True)
    C["model"] = C.get("model", pd.Series(index=C.index, dtype=object)).fillna("v0")
    S.to_csv(os.path.join(a.out_dir, "metrics_summary.csv"), index=False)
    PL.to_csv(os.path.join(a.out_dir, "per_label_metrics.csv"), index=False)
    C.to_csv(os.path.join(a.out_dir, "confusion_matrices.csv"), index=False)

    v0s = S[S.model == "v0"]
    lines = [f"# Final evaluation (scikit-learn {sklearn.__version__})", "",
             "v0 = TF-IDF + one-vs-rest logistic regression (baseline/train_baseline.py), threshold 0.5, "
             "trained only on the 2,000 template synthetic calls. No retraining or tuning on real calls.", "",
             "## Summary (v0)", "",
             md(v0s[["setting", "n", "exact_match", "hamming_loss", "micro_f1", "macro_f1", "macro_f1_present"]]), ""]
    for name in v0s.setting:
        lines += [f"## Per category: {name}", "", md(PL[(PL.model == "v0") & (PL.setting == name)]
                                                     [["label", "precision", "recall", "f1", "support", "predicted_positive"]]), ""]
    open(os.path.join(a.out_dir, "results.md"), "w").write("\n".join(lines) + "\n")
    pd.set_option("display.width", 220)
    print(S[["model", "setting", "n", "exact_match", "hamming_loss", "micro_f1", "macro_f1", "macro_f1_present"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
