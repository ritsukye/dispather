"""Adapt the frozen best model to real-call text WITHOUT using any real labels.

python eval/unlabeled_adaptation.py LABELS_CSV REAL_CALLS_CSV BASE_MODEL.joblib OUT_DIR

Unlabeled pool = transcript TEXT of real calls 50-517 only. Calls 0-49 are never used for
adaptation (not even their text), so they remain a fully held-out test. Labels are read only
for the final scoring.

Variants (all fixed before scoring):
  base        the frozen model as is
  em          label-frequency (prior) correction: per label, EM estimates the real positive rate
              from the model's own probabilities on the pool (Saerens et al. 2002), then Bayes' rule
              rescales every probability from the training prior to that estimate; the model's own
              thresholds are kept
  self        self-training: pseudo-label the most confident half of the pool, add them to the AI
              practice calls, retrain the same ensemble (LR + SVM, Bayes minimum-risk thresholds
              tuned only on held-out AI calls in real-call form)
  self+em     both (the variant chosen in advance)
"""
import os
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupShuffleSplit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from model.dispather_model import (ENSEMBLE_SETUPS, ENSEMBLE_SVM_SETUPS, LABELS, DispatherEnsemble,  # noqa: E402
                                   load, save, tune_thresholds_cost)
from model.train_ensemble import real_call_form  # noqa: E402

CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
MISS, FA = CFG["decision_costs"]["miss"], CFG["decision_costs"]["false_alarm"]
POOL_FRACTION = 0.5


def em_prior(p, prior_train, iters=200, tol=1e-6):
    """EM for one label's positive rate under prior shift; returns (estimated prior, adjusted probs)."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pi = prior_train
    for _ in range(iters):
        a = (pi / prior_train) * p
        b = ((1 - pi) / (1 - prior_train)) * (1 - p)
        q = a / (a + b)
        new = q.mean()
        if abs(new - pi) < tol:
            break
        pi = new
    return pi


def adjust(P, prior_train, prior_new):
    """Bayes' rule: rescale probabilities from the training prior to a new prior, per label."""
    P = np.clip(P, 1e-6, 1 - 1e-6)
    a = (prior_new / prior_train) * P
    b = ((1 - prior_new) / (1 - prior_train)) * (1 - P)
    return a / (a + b)


def scores(Y, P):
    return {"micro_f1": f1_score(Y, P, average="micro", zero_division=0),
            "macro_f1": f1_score(Y, P, average="macro", zero_division=0),
            "exact": float(np.mean((Y == P).all(1)))}


def train_with_pseudo(ai, pseudo):
    """Retrain the LR+SVM ensemble on AI calls + pseudo-labelled real calls; thresholds from held-out AI calls only."""
    setups = ENSEMBLE_SETUPS + ENSEMBLE_SVM_SETUPS
    groups = ai.template.astype(str).str.split("#").str[0]
    ths = []
    for seed in (0, 1, 2):
        fit_i, ho_i = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed).split(ai, groups=groups))
        ho = real_call_form(ai.iloc[ho_i], seed=99 + seed)
        fit = pd.concat([ai.iloc[fit_i][["text"] + LABELS], pseudo[["text"] + LABELS]], ignore_index=True)
        m = DispatherEnsemble(setups).fit(fit.text.tolist(), fit[LABELS].values)
        ths.append(tune_thresholds_cost(ho[LABELS].values, m.predict_proba(ho.text.tolist()), MISS, FA))
        print(f"  self-training split {seed} done", flush=True)
    th = {l: round(float(np.mean([t[l] for t in ths])), 2) for l in LABELS}
    full = pd.concat([ai[["text"] + LABELS], pseudo[["text"] + LABELS]], ignore_index=True)
    return DispatherEnsemble(setups, th).fit(full.text.tolist(), full[LABELS].values)


def main():
    labels_csv, real_csv, base_path, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    real = pd.read_csv(real_csv)[["call_id", "text"]].sort_values("call_id").reset_index(drop=True)
    pool = (real.call_id >= 50).values
    ai = pd.concat([pd.read_csv(os.path.join(ROOT, f"synthetic/ai_calls_v{i}.csv")) for i in (1, 2)], ignore_index=True)
    prior_train = ai[LABELS].values.mean(0)

    base = load(base_path)
    th = np.array([base.thresholds[l] for l in LABELS])
    P0 = base.predict_proba(real.text.tolist())
    variants = {"base": (P0 >= th).astype(int)}

    pri = np.array([em_prior(P0[pool, i], prior_train[i]) for i in range(len(LABELS))])
    Pem = adjust(P0, prior_train, pri)
    variants["em"] = (Pem >= th).astype(int)

    # self-training on the pool (pseudo-labels from the EM-adjusted probabilities and base thresholds)
    margin = np.abs(Pem[pool] - th).min(1)
    keep = np.argsort(-margin)[: int(POOL_FRACTION * pool.sum())]
    pseudo = real[pool].iloc[keep][["text"]].copy()
    pseudo[LABELS] = (Pem[pool][keep] >= th).astype(int)
    print(f"pseudo-labelled {len(pseudo)} pool calls; label rates {dict(zip(LABELS, pseudo[LABELS].mean().round(2)))}", flush=True)
    st = train_with_pseudo(ai, pseudo)
    save(st, os.path.join(out, "dispather_self_trained.joblib"))
    th2 = np.array([st.thresholds[l] for l in LABELS])
    P1 = st.predict_proba(real.text.tolist())
    variants["self"] = (P1 >= th2).astype(int)
    prior_train2 = pd.concat([ai[LABELS], pseudo[LABELS]]).values.mean(0)
    pri2 = np.array([em_prior(P1[pool, i], prior_train2[i]) for i in range(len(LABELS))])
    variants["self+em"] = (adjust(P1, prior_train2, pri2) >= th2).astype(int)

    # ---- scoring only from here
    lab = pd.read_csv(labels_csv).set_index("call_id").loc[real.call_id]
    Y = lab[LABELS].values
    test = (real.call_id < 50).values
    rows = []
    for name, P in variants.items():
        rows.append({"variant": name, **{f"0-49 {k}": v for k, v in scores(Y[test], P[test]).items()},
                     **{f"0-517 {k}": v for k, v in scores(Y, P).items()},
                     **{f"recall {l}": float((P[:, i] & Y[:, i]).sum() / max(Y[:, i].sum(), 1)) for i, l in enumerate(LABELS)},
                     **{f"precision {l}": float((P[:, i] & Y[:, i]).sum() / max(P[:, i].sum(), 1)) for i, l in enumerate(LABELS)}})
        pd.DataFrame({"call_id": real.call_id, **{f"pred_{l}": P[:, i] for i, l in enumerate(LABELS)}}).to_csv(
            os.path.join(out, f"predictions_{name}.csv"), index=False)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(out, "adaptation_results.csv"), index=False)
    pd.DataFrame({"label": LABELS, "training prior": prior_train.round(3), "EM estimate (pool)": pri.round(3),
                  "true rate in pool (for reference only)": Y[~test].mean(0).round(3)}).to_csv(os.path.join(out, "priors.csv"), index=False)
    pd.set_option("display.width", 250)
    print(R[["variant", "0-49 micro_f1", "0-49 macro_f1", "0-517 micro_f1", "0-517 macro_f1", "0-517 exact"]].round(3).to_string(index=False))
    print(pd.read_csv(os.path.join(out, "priors.csv")).to_string(index=False))


if __name__ == "__main__":
    main()
