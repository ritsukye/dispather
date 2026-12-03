"""TF-IDF + one-vs-rest logistic regression baseline for Dispather.

Usage: python3 train_baseline.py [data.csv] [report.md]

The CSV needs a `text` column, one 0/1 column per label, and optionally a
`template` column used to group rows so the same phrasing never appears in
both train and test (important for template-built synthetic data).
"""
import sys
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, hamming_loss
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline

LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]
THRESHOLD = 0.5  # GUESS: default; should be tuned per label on real data


def build():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True),  # no stop list: sklearn's drops "fire" and "not"
        OneVsRestClassifier(LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced")),
    )


def ps_bucket(row_p, row_s):
    return {(1, 0): "police only", (0, 1): "social only", (1, 1): "both", (0, 0): "neither"}[(row_p, row_s)]


def ps_confusion(Y_true, Y_pred):
    p, s = LABELS.index("police"), LABELS.index("social_services")
    order = ["police only", "social only", "both", "neither"]
    t = [ps_bucket(a, b) for a, b in Y_true[:, [p, s]]]
    q = [ps_bucket(a, b) for a, b in Y_pred[:, [p, s]]]
    ct = pd.crosstab(pd.Series(t, name="true"), pd.Series(q, name="predicted"))
    ct = ct.reindex(index=[o for o in order if o in ct.index], columns=order, fill_value=0)
    return ct


def md_table(df, index_name=""):
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join([index_name] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        out.append("| " + " | ".join([str(idx)] + [f"{v:.2f}" if isinstance(v, float) else str(v) for v in r]) + " |")
    return "\n".join(out)


def per_label_table(Y_true, Y_pred):
    rep = classification_report(Y_true, Y_pred, target_names=LABELS, output_dict=True, zero_division=0)
    rows = {k: rep[k] for k in LABELS + ["micro avg", "macro avg"]}
    df = pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]]
    df["support"] = df["support"].astype(int)
    return df


def main(data_path, report_path):
    df = pd.read_csv(data_path)
    X, Y = df["text"].to_numpy(dtype=object), df[LABELS].values
    groups = df["template"].values if "template" in df else np.arange(len(df))
    sections = [f"# Dispather baseline report\n\nData: `{data_path}` ({len(df)} transcripts)\n",
                "Label counts: " + ", ".join(f"{l} {int(df[l].sum())}" for l in LABELS) + "\n"]

    # 1) Random 80/20 split: optimistic, because templates leak into test.
    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=0)
    m = build().fit(Xtr, Ytr)
    Yp = (m.predict_proba(Xte) >= THRESHOLD).astype(int)
    sections += ["## A. Random 80/20 split (optimistic)\n",
                 "Same sentence templates appear in train and test, so this mostly measures memorisation.\n",
                 md_table(per_label_table(Yte, Yp), "label"), "",
                 f"Exact-match accuracy {np.mean((Yp == Yte).all(1)):.2f}, Hamming loss {hamming_loss(Yte, Yp):.3f}\n"]

    # 2) Grouped CV: no template shared between train and test.
    gkf = GroupKFold(n_splits=5)
    Yp_all = np.zeros_like(Y)
    for tr, te in gkf.split(X, Y, groups):
        mm = build().fit(X[tr], Y[tr])
        Yp_all[te] = (mm.predict_proba(X[te]) >= THRESHOLD).astype(int)
    sections += ["## B. 5-fold cross-validation grouped by template (more honest)\n",
                 "Every test sentence pattern is unseen in training. This is the number to watch.\n",
                 md_table(per_label_table(Y, Yp_all), "label"), "",
                 f"Exact-match accuracy {np.mean((Yp_all == Y).all(1)):.2f}, Hamming loss {hamming_loss(Y, Yp_all):.3f}\n"]

    ct = ps_confusion(Y, Yp_all)
    sections += ["## C. Police vs social services confusion (grouped CV)\n",
                 "Rows are the true police/social combination, columns are what the model predicted.\n",
                 md_table(ct, "true \\ predicted"), ""]
    p, s = LABELS.index("police"), LABELS.index("social_services")
    social_true = Y[:, s] == 1
    sent_police_instead = social_true & (Y[:, p] == 0) & (Yp_all[:, p] == 1)
    missed_social = social_true & (Yp_all[:, s] == 0)
    sections += [f"- Social-services-only calls that the model also sent police to: "
                 f"{sent_police_instead.sum()} of {(social_true & (Y[:, p] == 0)).sum()}",
                 f"- Calls needing social services where the model missed social services: "
                 f"{missed_social.sum()} of {social_true.sum()}\n"]

    errs = df[(Y[:, [p, s]] != Yp_all[:, [p, s]]).any(1)].copy()
    errs["pred"] = [", ".join(l for l, v in zip(LABELS, r) if v) or "(none)" for r in Yp_all[errs.index]]
    errs["true"] = [", ".join(l for l, v in zip(LABELS, r) if v) for r in Y[errs.index]]
    ex = errs.drop_duplicates("template").head(12)
    sections += ["### Example police/social mistakes (one per template)\n",
                 "| transcript | true | predicted |", "|---|---|---|"]
    sections += [f"| {r.text} | {r.true} | {r.pred} |" for r in ex.itertuples()]
    sections.append("")

    # 3) Most informative words per label, from a model fit on everything.
    full = build().fit(X, Y)
    vec, ovr = full.named_steps["tfidfvectorizer"], full.named_steps["onevsrestclassifier"]
    vocab = np.array(vec.get_feature_names_out())
    sections.append("## D. Top words pushing toward each label\n")
    for i, l in enumerate(LABELS):
        coef = ovr.estimators_[i].coef_[0]
        sections.append(f"- **{l}**: " + ", ".join(vocab[np.argsort(coef)[-10:][::-1]]))
    sections.append("")

    open(report_path, "w").write("\n".join(sections))
    print("\n".join(sections))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic_transcripts.csv",
         sys.argv[2] if len(sys.argv) > 2 else "baseline_report.md")
