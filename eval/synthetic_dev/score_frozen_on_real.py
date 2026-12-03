"""Step 3 (exploratory): fit the frozen spec on synthetic data only, then score it once on the real calls.

python eval/synthetic_dev/score_frozen_on_real.py DEV_DIR REAL_CALLS_CSV LABELS_CSV OUT_DIR

Everything the model learns (weights, Platt calibration) comes from dev_calls.csv:
calibration is fitted on out-of-fold synthetic predictions (seed-0 grouped folds, test_text form),
then the model is refit on all synthetic calls. Real labels are read only to score.
The 518 calls have been inspected and scored before, so this is an exploratory number.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_ablations as R  # noqa: E402

LABELS = R.LABELS


def boot_ci(Y, P, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(Y[i], P[i]) for i in (rng.integers(0, len(Y), len(Y)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def main():
    dev_dir, real_csv, labels_csv, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    spec = json.load(open(os.path.join(dev_dir, "frozen_spec.json")))["frozen_spec"]
    df = pd.read_csv(os.path.join(dev_dir, "dev_calls.csv"))
    Y = df[LABELS].values

    # calibration from out-of-fold synthetic predictions
    P_oof = np.zeros(Y.shape)
    for f in range(R.N_FOLDS):
        a, b = (df.fold_s0 != f).values, (df.fold_s0 == f).values
        P_oof[b] = R.ExpModel(spec).fit(df.train_text[a].tolist(), Y[a]).predict_proba(df.test_text[b].tolist())
    cal = R.calibrate(spec["calibration"], P_oof, Y) if spec["calibration"] != "none" else (lambda P: P)
    th = np.array([R.bayes_threshold(R.MISS[l], R.FA) for l in LABELS]) if spec["threshold"] == "bayes" else np.full(6, 0.5)
    model = R.ExpModel(spec).fit(df.train_text.tolist(), Y)

    # ---- real calls: scoring only
    real = pd.read_csv(real_csv)[["call_id", "text"]].merge(pd.read_csv(labels_csv)[["call_id"] + LABELS], on="call_id", validate="1:1")
    real = real.sort_values("call_id").reset_index(drop=True)
    P = (cal(model.predict_proba(real.text.tolist())) >= th).astype(int)
    Yr = real[LABELS].values
    pd.DataFrame({"call_id": real.call_id, **{f"pred_{l}": P[:, i] for i, l in enumerate(LABELS)}}).to_csv(
        os.path.join(out, "predictions_frozen_real.csv"), index=False)
    mi = lambda y, p: f1_score(y, p, average="micro", zero_division=0)  # noqa: E731
    ma = lambda y, p: f1_score(y, p, average="macro", zero_division=0)  # noqa: E731
    rows = []
    for name, m in [("0-49 (consensus)", real.call_id < 50), ("all 518", real.call_id >= 0), ("50-517", real.call_id >= 50)]:
        m = m.values
        r = R.metrics(Yr[m], P[m])
        lo, hi = boot_ci(Yr[m], P[m], mi)
        rows.append({"set": name, "n": int(m.sum()), "micro_f1": r["micro_f1"], "micro_ci": f"[{lo:.2f}, {hi:.2f}]",
                     "macro_f1": ma(Yr[m], P[m]), "exact": r["exact"], "hamming": r["hamming"],
                     "cost_per_call": r["cost_per_call"], "empty_rate": r["empty_rate"],
                     **{f"{l}_p": r[f"{l}_p"] for l in LABELS}, **{f"{l}_r": r[f"{l}_r"] for l in LABELS}})
    T = pd.DataFrame(rows)
    T.to_csv(os.path.join(out, "frozen_real_scores.csv"), index=False)
    pd.set_option("display.width", 250)
    print(T[["set", "n", "micro_f1", "micro_ci", "macro_f1", "exact", "hamming", "cost_per_call", "empty_rate"]].round(3).to_string(index=False))
    print(T[["set"] + [f"{l}_{k}" for l in LABELS for k in ("p", "r")]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
