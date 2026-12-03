"""Step 1 of the synthetic-only development suite: cleaned data, immutable groups, fixed folds.

python eval/synthetic_dev/build_dev_data.py OUT_DIR

Reads synthetic/ai_calls_v1.csv + ai_calls_v2.csv (never modified) and writes to OUT_DIR:
  dev_calls.csv   one row per AI call: uid, source, template, group_id, fold_s0..fold_s2,
                  train_text (cleaned), test_text (cleaned, in real-call form), six labels
  manifest.json   inputs (with sha256), cleaning rules, counts, seeds
No real call is read.

Cleaning (applied to every call):
  1. Drop dispatcher lines that name a responder type ("Paramedics are on the way",
     "I've got officers headed your way"). Label-neutral ones ("Help is on the way") stay.
  2. On calls labelled traffic, drop the stock home-only filler exchanges that make_ai_calls_v2
     adds to every call (porch light, weapons in the home, two story, gate code, ...): they
     don't fit a roadside scene. The dispatcher question and the caller's answer go together.
test_text: short calls (<= 150 words, the v1 style) are wrapped in make_ai_calls_v2 filler
(seed = row number) so held-out calls are long like real calls, then cleaned the same way.

Groups: template stem (v1 "combo__k", v2 core id), then any two calls from different stems
whose caller-only TF-IDF cosine is >= 0.5 are merged (cross-template 99.9th percentile is 0.23) (union-find), so near-duplicates never
straddle folds. Folds: 5 per seed (0, 1, 2), groups shuffled by seed and dealt greedily to
the smallest fold.
"""
import hashlib
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "synthetic"))
import make_ai_calls_v2 as mk  # noqa: E402
from model.dispather_model import LABELS, prep_text  # noqa: E402

SEEDS = (0, 1, 2)
N_FOLDS = 5
SHORT_WORDS = 150
DUP_COS = 0.5
MOTION = re.compile(r"\b(on (the|their|your) way|en ?route|coming|rolling|headed|sending|dispatch(ed|ing)?|out to you)\b", re.I)
RESPONDER = re.compile(r"\b(police|officers?|cops?|deputies|deputy|patrol|paramedics?|medics?|ambulance|ems|"
                       r"fire ?(department|truck|engine|fighters?|crew)?|firefighters?|engine|tow|units?|troopers?)\b", re.I)
HOME_ONLY = {d for ex in mk.NEUTRAL for s, d in ex[:1] if s == "D" and any(k in d.lower() for k in (
    "outside of the building", "front door", "dogs at the address", "weapons in the home", "porch light",
    "house or an apartment", "gate code", "parking out front", "door unlocked for them", "two story", "tv on"))}


def names_responder(line_text):
    return bool(MOTION.search(line_text) and RESPONDER.search(line_text))


def clean(text, traffic):
    out, skip_answer = [], False
    for line in str(text).split("\n"):
        who, _, t = line.partition(":")
        w, t = who.strip().lower(), t.strip()
        if skip_answer and w == "caller":
            skip_answer = False
            continue
        skip_answer = False
        if w.startswith("dispatcher"):
            if names_responder(t):
                continue
            if traffic and t in HOME_ONLY:
                skip_answer = True
                continue
        out.append(line)
    return "\n".join(out)


def short_core(text):
    lines = []
    for line in str(text).split("\n"):
        who, _, t = line.partition(":")
        t = t.strip()
        if who.strip().lower().startswith("dispatcher"):
            if t and not names_responder(t) and not re.fullmatch(r"911\.?", t):
                lines.append(("D", t))
        elif t:
            lines.append(("C", t))
    return lines


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    srcs = [os.path.join(ROOT, f"synthetic/ai_calls_v{i}.csv") for i in (1, 2)]
    parts = []
    for i, p in enumerate(srcs, 1):
        d = pd.read_csv(p)
        d["source"] = f"ai_calls_v{i}"
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["uid"] = df.source + ":" + df.id.astype(str)
    df["stem"] = df.source.str[-2:] + "/" + df.template.astype(str).str.split("#").str[0]

    train_t, test_t, removed = [], [], 0
    for k, r in enumerate(df.itertuples()):
        tr = bool(r.traffic)
        c = clean(r.text, tr)
        removed += len(str(r.text).split("\n")) - len(c.split("\n"))
        train_t.append(c)
        if len(str(r.text).split()) <= SHORT_WORDS:
            core = short_core(r.text)
            y = {l: int(getattr(r, l)) for l in LABELS}
            wrapped = mk.build({"lines": core, "y": y}, random.Random(10_000 + k), 0) if any(s == "C" for s, _ in core) else r.text
            test_t.append(clean(wrapped, tr))
        else:
            test_t.append(c)
    df["train_text"], df["test_text"] = train_t, test_t

    # ---- groups: template stem + near-duplicate merge
    stems = sorted(df.stem.unique())
    parent = {s: s for s in stems}

    def find(s):
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2).fit_transform(
        [prep_text(t, "caller_only") for t in df.train_text])
    S = (X @ X.T).tocoo()
    st = df.stem.values
    merges = 0
    for a, b, v in zip(S.row, S.col, S.data):
        if a < b and v >= DUP_COS and st[a] != st[b]:
            ra, rb = find(st[a]), find(st[b])
            if ra != rb:
                parent[rb] = ra
                merges += 1
    df["group_id"] = [find(s) for s in df.stem]
    gsize = df.group_id.value_counts()

    for seed in SEEDS:
        gs = list(gsize.index)
        random.Random(seed).shuffle(gs)
        gs.sort(key=lambda g: -gsize[g])  # stable: big groups first, ties in shuffled order
        load, fold_of = [0] * N_FOLDS, {}
        for g in gs:
            f = int(np.argmin(load))
            fold_of[g] = f
            load[f] += gsize[g]
        df[f"fold_s{seed}"] = df.group_id.map(fold_of)

    cols = ["uid", "source", "template", "group_id"] + [f"fold_s{s}" for s in SEEDS] + ["train_text", "test_text"] + LABELS
    df[cols].to_csv(os.path.join(out, "dev_calls.csv"), index=False)
    man = {
        "suite": "synthetic_dev_v1", "real_calls_read": False,
        "inputs": {os.path.relpath(p, ROOT): sha(p) for p in srcs},
        "n_calls": len(df), "n_template_stems": len(stems), "near_duplicate_merges": merges,
        "n_groups": int(gsize.size), "largest_group": int(gsize.max()),
        "near_duplicate_cosine": DUP_COS, "short_call_words": SHORT_WORDS, "seeds": list(SEEDS), "n_folds": N_FOLDS,
        "lines_removed_by_cleaning": removed, "home_only_filler_questions": sorted(HOME_ONLY),
        "fold_sizes": {f"s{s}": df[f"fold_s{s}"].value_counts().sort_index().tolist() for s in SEEDS},
        "label_rates": df[LABELS].mean().round(3).to_dict(),
        "test_text_median_words": int(pd.Series(test_t).str.split().str.len().median()),
        "train_text_median_words": int(pd.Series(train_t).str.split().str.len().median()),
    }
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in man.items() if k != "home_only_filler_questions"}, indent=1))


if __name__ == "__main__":
    main()
