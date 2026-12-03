"""Step 2: controlled one-change-at-a-time ablations on synthetic grouped folds only.

python eval/synthetic_dev/run_ablations.py DEV_DIR [--stage ablate|combine|curves|all] [--jobs 4]

DEV_DIR is the output of build_dev_data.py. No real call is read anywhere in this file.

Protocol (fixed before any result was seen)
-------------------------------------------
* Each variant is fitted 15 times: 3 seeds x 5 grouped folds (folds from dev_calls.csv).
  Models train on train_text of 4 folds and predict test_text (real-call form) of the 5th.
  Per seed, the 5 out-of-fold predictions are pooled and scored; results are mean (sd) over seeds.
* Thresholds "f1" / "cost" and calibration are fitted on inner out-of-fold predictions:
  3 grouped inner folds inside the 4 training folds (test_text form). The outer fold is never used.
* BASELINE: full text, word 1-2 gram TF-IDF, whole-call scoring, logistic regression C = 4,
  class_weight balanced, threshold 0.5 (the v0/v1 core).
* Adoption rule versus the baseline, judged per seed (paired, same folds):
    micro F1 drop no worse than 0.01 on average, AND either
    (a) macro F1 gain >= 0.01 in every seed and >= 0.015 on average, or
    (b) cost per call lower in every seed and >= 0.05 lower on average.
* combine: from each axis take the adopted variant with the best mean macro F1 (cost breaks ties),
  stack them on the baseline, rerun, and freeze the result in frozen_spec.json only if the stack
  itself passes the rule; otherwise freeze the single best adopted change (or the baseline).
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy.special import logit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import ClassifierChain
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from model.dispather_model import LABELS, bayes_threshold, chunks_of, prep_text, tune_thresholds, tune_thresholds_cost  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
MISS, FA = CFG["decision_costs"]["miss"], CFG["decision_costs"]["false_alarm"]
SEEDS, N_FOLDS, N_INNER = (0, 1, 2), 5, 3

BASE = {"text": "full", "features": "word", "scoring": "whole", "clf": "logreg", "C": 4.0, "svm_C": 0.5,
        "class_weight": "balanced", "threshold": "0.5", "calibration": "none", "train_frac": 1.0}

# axis -> list of (name, change). One change at a time from BASE.
ABLATIONS = {
    "features": [("char 3-5", {"features": "char"}), ("word+char", {"features": "word+char"})],
    "text/scoring": [("caller-only", {"text": "caller_only"}), ("chunks max", {"scoring": "chunks_max"}),
                     ("chunks mean", {"scoring": "chunks_mean"}), ("hybrid whole+max", {"scoring": "hybrid"})],
    "LR C": [(f"LR C={c}", {"C": c}) for c in (0.1, 0.3, 1.0, 3.0, 10.0)],
    "classifier": [(f"SVM C={c}", {"clf": "svm", "svm_C": c}) for c in (0.1, 0.3, 1.0, 3.0)]
                  + [("complement NB", {"clf": "cnb"}), ("NB-SVM (NB-weighted LR)", {"clf": "nbsvm"}),
                     ("classifier chain (LR)", {"clf": "chain"})],
    "class weight": [("no weighting", {"class_weight": "none"}), ("sqrt-balanced", {"class_weight": "sqrt"})],
    "threshold": [("max-F1 (inner)", {"threshold": "f1"}), ("min-cost (inner)", {"threshold": "cost"}),
                  ("Bayes cutoff, raw probs", {"threshold": "bayes"})],
    "calibration": [("Platt + Bayes cutoff", {"calibration": "sigmoid", "threshold": "bayes"}),
                    ("isotonic + Bayes cutoff", {"calibration": "isotonic", "threshold": "bayes"})],
}


# ------------------------------------------------------------------ model
def featurizer(kind):
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2)
    return {"word": word, "char": char, "word+char": FeatureUnion([("w", word), ("c", char)])}[kind]


def weights(y, mode):
    if mode == "none":
        return None
    pos = max(y.mean(), 1e-6)
    w = (1 - pos) / pos
    return {0: 1.0, 1: float(w if mode == "balanced" else np.sqrt(w))}


class Constant:
    """Stand-in when a training split has only one class for a label (whole groups carry some labels)."""
    def __init__(self, v):
        self.v = float(v)

    def predict_proba(self, X):
        return np.column_stack([np.full(X.shape[0], 1 - self.v), np.full(X.shape[0], self.v)])


class ExpModel:
    def __init__(self, cfg):
        self.cfg = cfg

    def fit(self, texts, Y):
        c = self.cfg
        X = [prep_text(t, c["text"]) for t in texts]
        if c["clf"] == "nbsvm":
            self.vec = CountVectorizer(ngram_range=(1, 2), binary=True)
            Xb = self.vec.fit_transform(X)
            self.r, self.clfs = [], []
            for i in range(Y.shape[1]):
                p = np.asarray(Xb[Y[:, i] == 1].sum(0)).ravel() + 1
                q = np.asarray(Xb[Y[:, i] == 0].sum(0)).ravel() + 1
                r = np.log((p / p.sum()) / (q / q.sum()))
                self.r.append(r)
                if Y[:, i].min() == Y[:, i].max():
                    self.clfs.append(Constant(Y[0, i]))
                    continue
                self.clfs.append(LogisticRegression(C=c["C"], max_iter=3000, class_weight=weights(Y[:, i], c["class_weight"]))
                                 .fit(Xb.multiply(r).tocsr(), Y[:, i]))
            return self
        self.vec = featurizer(c["features"])
        Xt = self.vec.fit_transform(X)
        if c["clf"] == "chain":
            cw = "balanced" if c["class_weight"] == "balanced" else None
            self.chain = ClassifierChain(LogisticRegression(C=c["C"], max_iter=3000, class_weight=cw),
                                         order=list(range(Y.shape[1]))).fit(Xt, Y)
            return self
        self.clfs = []
        for i in range(Y.shape[1]):
            y, cw = Y[:, i], weights(Y[:, i], c["class_weight"])
            if y.min() == y.max():
                self.clfs.append(Constant(y[0]))
                continue
            if c["clf"] == "logreg":
                m = LogisticRegression(C=c["C"], max_iter=3000, class_weight=cw)
            elif c["clf"] == "svm":
                m = CalibratedClassifierCV(LinearSVC(C=c["svm_C"], class_weight=cw), method="sigmoid", cv=3)
            elif c["clf"] == "cnb":
                m = ComplementNB(alpha=0.1)
            else:
                raise ValueError(c["clf"])
            self.clfs.append(m.fit(Xt, y))
        return self

    def _proba(self, X):
        if self.cfg["clf"] == "nbsvm":
            Xb = self.vec.transform(X)
            return np.column_stack([m.predict_proba(Xb.multiply(r).tocsr())[:, 1] for m, r in zip(self.clfs, self.r)])
        Xt = self.vec.transform(X)
        if self.cfg["clf"] == "chain":
            return self.chain.predict_proba(Xt)
        return np.column_stack([m.predict_proba(Xt)[:, 1] for m in self.clfs])

    def predict_proba(self, texts):
        mode, sc = self.cfg["text"], self.cfg["scoring"]
        whole = self._proba([prep_text(t, mode) for t in texts])
        if sc == "whole":
            return whole
        chunks, owner = [], []
        for i, t in enumerate(texts):
            cs = chunks_of(t, 6, 3)
            chunks += [prep_text(x, mode) for x in cs]
            owner += [i] * len(cs)
        cp, owner = self._proba(chunks), np.asarray(owner)
        mx = np.zeros_like(whole)
        np.maximum.at(mx, owner, cp)
        mean = np.zeros_like(whole)
        np.add.at(mean, owner, cp)
        mean /= np.bincount(owner, minlength=len(texts))[:, None]
        return {"chunks_max": np.maximum(whole, mx), "chunks_mean": mean, "hybrid": (whole + mx) / 2}[sc]


# ------------------------------------------------------------------ decision layer
def calibrate(kind, p_in, y_in):
    """Per-label calibration map fitted on inner out-of-fold probabilities."""
    maps = []
    for i in range(p_in.shape[1]):
        if y_in[:, i].min() == y_in[:, i].max():
            maps.append(lambda p, v=float(y_in[0, i]): np.full(len(p), v))
        elif kind == "sigmoid":
            z = logit(np.clip(p_in[:, i], 1e-6, 1 - 1e-6)).reshape(-1, 1)
            lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y_in[:, i])
            maps.append(lambda p, lr=lr: lr.predict_proba(logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1])
        else:
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_in[:, i], y_in[:, i])
            maps.append(iso.predict)
    return lambda P: np.column_stack([f(P[:, i]) for i, f in enumerate(maps)])


def run_fold(cfg, df, seed, fold):
    fc = f"fold_s{seed}"
    tr = df[df[fc] != fold]
    te = df[df[fc] == fold]
    if cfg["train_frac"] < 1.0:  # learning curve: keep a seed-fixed fraction of training GROUPS
        g = np.array(sorted(tr.group_id.unique()))
        rng = np.random.default_rng(1000 * seed + fold)
        keep = set(rng.permutation(g)[: max(1, int(round(cfg["train_frac"] * len(g))))])
        tr = tr[tr.group_id.isin(keep)]
    Ytr = tr[LABELS].values
    th = np.full(len(LABELS), 0.5)
    cal = None
    if cfg["threshold"] in ("f1", "cost") or cfg["calibration"] != "none":
        inner_fold = tr.group_id.map({g: k % N_INNER for k, g in enumerate(
            np.random.default_rng(seed + 7 * fold).permutation(sorted(tr.group_id.unique())))})
        P_in = np.zeros(Ytr.shape)
        for k in range(N_INNER):
            a, b = (inner_fold != k).values, (inner_fold == k).values
            m = ExpModel(cfg).fit(tr.train_text[a].tolist(), Ytr[a])
            P_in[b] = m.predict_proba(tr.test_text[b].tolist())
        if cfg["calibration"] != "none":
            cal = calibrate(cfg["calibration"], P_in, Ytr)
        elif cfg["threshold"] == "f1":
            t = tune_thresholds(Ytr, P_in)
            th = np.array([t[l] for l in LABELS])
        else:
            t = tune_thresholds_cost(Ytr, P_in, MISS, FA)
            th = np.array([t[l] for l in LABELS])
    if cfg["threshold"] == "bayes":
        th = np.array([bayes_threshold(MISS[l], FA) for l in LABELS])
    m = ExpModel(cfg).fit(tr.train_text.tolist(), Ytr)
    P = m.predict_proba(te.test_text.tolist())
    if cal is not None:
        P = cal(P)
    return te.index.values, (P >= th).astype(int)


# ------------------------------------------------------------------ metrics
def metrics(Y, P):
    Y, P = Y.astype(bool), P.astype(bool)
    tp, fp, fn = (Y & P).sum(0), (~Y & P).sum(0), (Y & ~P).sum(0)
    prec = np.divide(tp, tp + fp, out=np.zeros(len(LABELS)), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros(len(LABELS)), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(len(LABELS)), where=(prec + rec) > 0)
    mi = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
    out = {"exact": float((Y == P).all(1).mean()), "hamming": float((Y != P).mean()), "micro_f1": float(mi),
           "macro_f1": float(f1.mean()), "pred_labels_per_call": float(P.sum(1).mean()),
           "empty_rate": float((P.sum(1) == 0).mean()),
           "cost_per_call": float(sum(MISS[l] * fn[i] + FA * fp[i] for i, l in enumerate(LABELS)) / len(Y))}
    for i, l in enumerate(LABELS):
        out.update({f"{l}_p": float(prec[i]), f"{l}_r": float(rec[i]), f"{l}_f1": float(f1[i]),
                    f"{l}_fn": int(fn[i]), f"{l}_fp": int(fp[i])})
    return out


def evaluate(cfg, df, jobs, cache_dir, name):
    key = json.dumps(cfg, sort_keys=True)
    path = os.path.join(cache_dir, hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(run_fold)(cfg, df, s, f) for s in SEEDS for f in range(N_FOLDS))
    per_seed = []
    Y = df[LABELS].values
    for si, s in enumerate(SEEDS):
        P = np.zeros_like(Y)
        for idx, p in res[si * N_FOLDS:(si + 1) * N_FOLDS]:
            P[df.index.get_indexer(idx)] = p
        per_seed.append(metrics(Y, P))
    out = {"name": name, "cfg": cfg, "per_seed": per_seed, "seconds": round(time.time() - t0, 1)}
    json.dump(out, open(path, "w"), indent=1)
    print(f"  {name:32s} micro {np.mean([m['micro_f1'] for m in per_seed]):.3f} "
          f"macro {np.mean([m['macro_f1'] for m in per_seed]):.3f} cost {np.mean([m['cost_per_call'] for m in per_seed]):.3f} "
          f"({out['seconds']}s)", flush=True)
    return out


def adopt(res, base):
    d = lambda k: np.array([a[k] - b[k] for a, b in zip(res["per_seed"], base["per_seed"])])  # noqa: E731
    dmi, dma, dco = d("micro_f1"), d("macro_f1"), d("cost_per_call")
    a = (dma >= 0.01).all() and dma.mean() >= 0.015
    b = (dco < 0).all() and dco.mean() <= -0.05
    return bool(dmi.mean() >= -0.01 and (a or b)), dmi.mean(), dma.mean(), dco.mean()


def row(axis, res, base):
    ps = res["per_seed"]
    ok, dmi, dma, dco = adopt(res, base) if res is not base else (False, 0, 0, 0)
    r = {"axis": axis, "variant": res["name"]}
    for k in ("micro_f1", "macro_f1", "exact", "hamming", "cost_per_call", "pred_labels_per_call", "empty_rate"):
        v = np.array([m[k] for m in ps])
        r[k] = v.mean()
        r[k + "_sd"] = v.std(ddof=1)
    r.update({"d_micro": dmi, "d_macro": dma, "d_cost": dco, "adopt": ok if res is not base else "baseline"})
    for l in LABELS:
        r[f"{l}_f1"] = np.mean([m[f"{l}_f1"] for m in ps])
        r[f"{l}_fn"] = np.mean([m[f"{l}_fn"] for m in ps])
        r[f"{l}_fp"] = np.mean([m[f"{l}_fp"] for m in ps])
    return r


def write_table(rows, out, title):
    R = pd.DataFrame(rows)
    R.to_csv(out + ".csv", index=False)
    f = lambda r, k: f"{r[k]:.3f} ({r[k + '_sd']:.3f})"  # noqa: E731
    lines = [f"# {title}", "", "Synthetic grouped 5-fold CV, 3 seeds, held-out calls in real-call form. mean (sd over seeds). "
             "Δ = paired difference vs baseline. No real calls used.", "",
             "| axis | variant | micro F1 | macro F1 | exact | Hamming | cost/call | labels/call | empty | Δmicro | Δmacro | Δcost | adopt |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in R.iterrows():
        lines.append(f"| {r.axis} | {r.variant} | {f(r, 'micro_f1')} | {f(r, 'macro_f1')} | {r.exact:.3f} | {r.hamming:.3f} | "
                     f"{f(r, 'cost_per_call')} | {r.pred_labels_per_call:.2f} | {r.empty_rate:.3f} | {r.d_micro:+.3f} | "
                     f"{r.d_macro:+.3f} | {r.d_cost:+.3f} | {r.adopt} |")
    lines += ["", "## Per-label F1 and errors (mean false negatives / false positives over seeds, 2421 calls)", "",
              "| variant | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for _, r in R.iterrows():
        lines.append(f"| {r.variant} | " + " | ".join(f"{r[l + '_f1']:.2f} ({r[l + '_fn']:.0f}/{r[l + '_fp']:.0f})" for l in LABELS) + " |")
    open(out + ".md", "w").write("\n".join(lines) + "\n")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dev_dir")
    ap.add_argument("--stage", default="all", choices=["ablate", "combine", "curves", "all"])
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    df = pd.read_csv(os.path.join(a.dev_dir, "dev_calls.csv"))
    cache = os.path.join(a.dev_dir, "cache")
    os.makedirs(cache, exist_ok=True)
    print("baseline", flush=True)
    base = evaluate(BASE, df, a.jobs, cache, "baseline")

    if a.stage in ("ablate", "combine", "all"):
        rows, results = [row("—", base, base)], {}
        for axis, variants in ABLATIONS.items():
            print(axis, flush=True)
            for name, ch in variants:
                res = evaluate({**BASE, **ch}, df, a.jobs, cache, name)
                results[(axis, name)] = (ch, res)
                rows.append(row(axis, res, base))
        R = write_table(rows, os.path.join(a.dev_dir, "ablation_table"), "One-change-at-a-time ablations")

    if a.stage in ("combine", "all"):
        picks = {}
        for axis in ABLATIONS:
            cand = R[(R.axis == axis) & (R.adopt == True)]  # noqa: E712
            if len(cand):
                best = cand.sort_values(["macro_f1", "cost_per_call"], ascending=[False, True]).iloc[0]
                picks[axis] = (best.variant, results[(axis, best.variant)][0])
        spec, stacked = dict(BASE), None
        for axis, (_, ch) in picks.items():
            if axis == "calibration":
                spec["calibration"] = ch["calibration"]
                spec["threshold"] = ch["threshold"]
            elif axis == "threshold" and "calibration" in picks:
                continue  # calibration already sets the decision rule
            else:
                spec.update(ch)
        rows2 = [row("—", base, base)]
        if picks:
            stacked = evaluate(spec, df, a.jobs, cache, "stack: " + " + ".join(v for v, _ in picks.values()))
            rows2.append(row("combined", stacked, base))
        ok = stacked is not None and adopt(stacked, base)[0]
        if ok:
            frozen, why = spec, "the stacked changes pass the adoption rule"
        elif picks:
            best = R[R.adopt == True].sort_values(["macro_f1", "cost_per_call"], ascending=[False, True]).iloc[0]  # noqa: E712
            frozen = {**BASE, **results[(best.axis, best.variant)][0]}
            why = f"the stack failed the rule, so the single best adopted change ({best.variant}) is kept"
        else:
            frozen, why = BASE, "no change passed the adoption rule"
        write_table(rows2, os.path.join(a.dev_dir, "combined_table"), "Stacked adopted changes vs baseline")
        json.dump({"frozen_spec": frozen, "reason": why, "adopted_per_axis": {k: v for k, (v, _) in picks.items()},
                   "baseline": BASE, "adoption_rule": adopt.__doc__ or "see run_ablations.py docstring",
                   "real_calls_used": False}, open(os.path.join(a.dev_dir, "frozen_spec.json"), "w"), indent=2)
        print("frozen:", why, frozen, flush=True)

    if a.stage in ("curves", "all"):
        spec_path = os.path.join(a.dev_dir, "frozen_spec.json")
        frozen = json.load(open(spec_path))["frozen_spec"] if os.path.exists(spec_path) else BASE
        lc = []
        for label, cfg in [("baseline", BASE), ("frozen spec", frozen)]:
            for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
                res = evaluate({**cfg, "train_frac": frac}, df, a.jobs, cache, f"{label} @ {int(frac * 100)}%")
                for s, m in zip(SEEDS, res["per_seed"]):
                    lc.append({"model": label, "train_groups_pct": int(frac * 100), "seed": s, **{k: m[k] for k in
                               ("micro_f1", "macro_f1", "cost_per_call")}})
            if cfg == BASE and frozen == BASE:
                break
        L = pd.DataFrame(lc)
        L.to_csv(os.path.join(a.dev_dir, "learning_curves.csv"), index=False)
        plot_curves(L, os.path.join(a.dev_dir, "learning_curves"))


def plot_curves(L, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {"baseline": "#257de0", "frozen spec": "#f47230"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, k, t in zip(axes, ("macro_f1", "cost_per_call"), ("Macro F1 (higher is better)", "Cost per call (lower is better)")):
        for mname, d in L.groupby("model", sort=False):
            g = d.groupby("train_groups_pct")[k]
            mu, sd = g.mean(), g.std(ddof=1)
            ax.plot(mu.index, mu.values, marker="o", color=colors.get(mname, "#555"), label=mname, lw=2)
            ax.fill_between(mu.index, mu - sd, mu + sd, color=colors.get(mname, "#555"), alpha=0.15, lw=0)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("% of training template groups used")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle("Learning curves, synthetic grouped CV (mean ± sd over 3 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=200)
    fig.savefig(out + ".pdf")


if __name__ == "__main__":
    # run via the importable module so joblib workers can unpickle run_fold
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import run_ablations
    run_ablations.main()
