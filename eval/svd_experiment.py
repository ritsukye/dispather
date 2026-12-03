"""Does truncated SVD (LSA) on the TF-IDF features help? Choices never look at real calls.

python eval/svd_experiment.py LABELS_CSV REAL_CALLS_CSV OUT_DIR

A. v0 family: the v0 setup (template synthetic calls, full text, word n-grams, threshold 0.5)
   with SVD k components. k is chosen by 5-fold grouped CV on the synthetic calls.
B. AI-call family: trained on synthetic/ai_calls_v1+v2, two setups (full/word/whole and
   caller_only/word/chunks) x k. Per-label thresholds and the choice of (setup, k) come from
   held-out AI calls in real-call form (3 template splits), exactly as model/train_ensemble.py.
Real calls (0-49 consensus, all 518) are only scored, after every choice is fixed.
Writes svd_results.csv and svd_results.md to OUT_DIR.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.dispather_model import LABELS, DispatherModel, tune_thresholds  # noqa: E402
from model.train_ensemble import real_call_form  # noqa: E402

labels_csv, real_csv, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
real = pd.read_csv(real_csv)[["call_id", "text"]].merge(pd.read_csv(labels_csv), on="call_id", validate="1:1")
Yr, test = real[LABELS].values, (real.call_id < 50).values
mi = lambda Y, P: f1_score(Y, P, average="micro", zero_division=0)  # noqa: E731
ma = lambda Y, P: f1_score(Y, P, average="macro", zero_division=0)  # noqa: E731
rows = []


def real_scores(P):
    return {"real0-49 micro": mi(Yr[test], P[test]), "real0-517 micro": mi(Yr, P), "real0-517 macro": ma(Yr, P),
            "real0-517 exact": float(np.mean((Yr == P).all(1))),
            "medical recall": float((P[:, 3] & Yr[:, 3]).sum() / Yr[:, 3].sum())}


# ---------------- A. v0 family
syn = pd.read_csv(os.path.join(ROOT, "baseline", "synthetic_transcripts.csv"))
Xs, Ys, gs = syn.text.tolist(), syn[LABELS].values, syn.template.values
for k in [0, 50, 100, 200, 300, 500]:
    cfg = {"text": "full", "features": "word", "scoring": "whole", "C": 4.0, "svd": k}
    Pg = np.zeros_like(Ys)
    for tr, te in GroupKFold(n_splits=5).split(Xs, Ys, gs):
        m = DispatherModel(cfg).fit([Xs[i] for i in tr], Ys[tr])
        Pg[te] = (m.predict_proba([Xs[i] for i in te]) >= 0.5).astype(int)
    m = DispatherModel(cfg).fit(Xs, Ys)
    P = (m.predict_proba(real.text.tolist()) >= 0.5).astype(int)
    rows.append({"family": "A: v0 (template data, cutoff 0.5)", "setup": "full/word/whole", "svd_k": k or "none",
                 "selection score": mi(Ys, Pg), "selection on": "synthetic grouped CV micro F1", **real_scores(P)})
    print(rows[-1], flush=True)

# ---------------- B. AI-call family
ai = pd.concat([pd.read_csv(os.path.join(ROOT, f"synthetic/ai_calls_v{i}.csv")) for i in (1, 2)], ignore_index=True)
groups = ai.template.astype(str).str.split("#").str[0]
splits = [next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=s).split(ai, groups=groups)) for s in (0, 1, 2)]
held = [real_call_form(ai.iloc[h], seed=99 + s) for s, (_, h) in enumerate(splits)]
for setup in ["full/word/whole", "caller_only/word/chunks"]:
    t, f, sc = setup.split("/")
    for k in [0, 100, 300, 600]:
        cfg = {"text": t, "features": f, "scoring": sc, "svd": k}
        ths, hs = [], []
        for (fit_i, _), ho in zip(splits, held):
            m = DispatherModel(cfg).fit(ai.iloc[fit_i].text.tolist(), ai.iloc[fit_i][LABELS].values)
            ph = m.predict_proba(ho.text.tolist())
            th = tune_thresholds(ho[LABELS].values, ph)
            ths.append(th)
            hs.append(mi(ho[LABELS].values, (ph >= np.array([th[l] for l in LABELS])).astype(int)))
        th = {l: float(np.mean([x[l] for x in ths])) for l in LABELS}
        m = DispatherModel(cfg, th).fit(ai.text.tolist(), ai[LABELS].values)
        P = m.predict(real.text.tolist())
        rows.append({"family": "B: AI-call model (tuned cutoffs)", "setup": setup, "svd_k": k or "none",
                     "selection score": float(np.mean(hs)), "selection on": "held-out AI calls micro F1 (3 splits)",
                     **real_scores(P)})
        print(rows[-1], flush=True)

R = pd.DataFrame(rows)
R.to_csv(os.path.join(out, "svd_results.csv"), index=False)
lines = ["# Truncated SVD (LSA) experiment", "",
         "Selection columns use only synthetic/AI data; real-call columns are scored after choices are fixed.", ""]
for fam, d in R.groupby("family", sort=False):
    best = d.loc[d["selection score"].idxmax()]
    lines += [f"## {fam}", "", "| setup | SVD k | selection score | real 0-49 micro | real 0-517 micro | real 0-517 macro | exact | medical recall |",
              "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.setup} | {r.svd_k} | {r['selection score']:.3f} | {r['real0-49 micro']:.3f} | {r['real0-517 micro']:.3f} | "
              f"{r['real0-517 macro']:.3f} | {r['real0-517 exact']:.3f} | {r['medical recall']:.2f} |" for _, r in d.iterrows()]
    lines += ["", f"Chosen by the selection score: **{best.setup}, k = {best.svd_k}** "
              f"(real 0-517 micro F1 {best['real0-517 micro']:.3f}).", ""]
open(os.path.join(out, "svd_results.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
