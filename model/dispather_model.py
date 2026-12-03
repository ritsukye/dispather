"""Dispather model v1: TF-IDF + logistic regression with the fixes found on real calls.

The v0 model was trained on short AI practice calls (about 6 lines each) and
tested on long real calls. On the real calls it was almost never wrong when it
said yes (precision about 1.0) but missed most labels (medical recall 0.11),
because its probabilities on long, unfamiliar text sit far below 0.5.

This module adds three switches that `model/compare_models.py` tries out:

    text      "full"         every line of the call
              "caller_only"  drop the Dispatcher lines. In the AI calls the
                             dispatcher nearly always names the responder
                             ("Paramedics are on the way"), which the model can
                             learn as a shortcut instead of what the caller says.
    features  "word"         word 1-2 grams (the v0 model)
              "word+char"    adds character 3-5 grams, which cope better with
                             transcription typos and word forms
    scoring   "whole"        score the whole call at once (v0)
              "chunks"       also score overlapping windows of a few lines that
                             look like the short training calls, and keep the
                             highest probability per label

and one threshold per label instead of 0.5 everywhere (see tune_thresholds).

Save a trained model with `save()` and use it with `load()` + `predict()`.
"""
import json
import os
import re

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]

DEFAULT = {"text": "full", "features": "word", "scoring": "whole",
           "C": 4.0, "chunk_lines": 6, "chunk_step": 3}

THRESHOLD_GRID = np.round(np.arange(0.02, 0.91, 0.01), 2)

_SPEAKER = re.compile(r"^\s*(dispatcher|operator|911|caller)\s*:", re.I)
_DISPATCH = re.compile(r"^\s*(dispatcher|operator|911)\s*:", re.I)


# ---------------------------------------------------------------- text prep
def lines_of(text):
    return [l for l in str(text).splitlines() if l.strip()]


def prep_text(text, mode="full"):
    """Return the text the model sees. caller_only drops Dispatcher lines (falls
    back to the full text when a call has no speaker tags or no caller lines)."""
    if mode == "full":
        return str(text)
    if mode != "caller_only":
        raise ValueError(f"unknown text mode {mode!r}")
    ls = lines_of(text)
    if not any(_SPEAKER.match(l) for l in ls):
        return str(text)
    kept = [l for l in ls if not _DISPATCH.match(l)]
    return "\n".join(kept) if kept else str(text)


def chunks_of(text, n_lines=6, step=3):
    """Overlapping windows of n_lines lines (the whole text if it is short)."""
    ls = lines_of(text)
    if len(ls) <= n_lines:
        return ["\n".join(ls) or str(text)]
    starts = list(range(0, len(ls) - n_lines + 1, step))
    if starts[-1] != len(ls) - n_lines:
        starts.append(len(ls) - n_lines)
    return ["\n".join(ls[s:s + n_lines]) for s in starts]


# ---------------------------------------------------------------- model
def build_pipeline(cfg):
    cfg = {**DEFAULT, **cfg}
    word = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)  # no stop list: sklearn's drops "fire" and "not"
    if cfg["features"] == "word":
        feats = word
    elif cfg["features"] == "word+char":
        feats = FeatureUnion([("word", word),
                              ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                                       sublinear_tf=True, min_df=2))])
    else:
        raise ValueError(f"unknown features {cfg['features']!r}")
    if cfg.get("clf", "logreg") == "logreg":
        base = LogisticRegression(C=cfg["C"], max_iter=3000, class_weight="balanced")
    elif cfg["clf"] == "svm":
        # Linear SVM (hinge loss, max margin). It has no probabilities, so Platt
        # scaling (a sigmoid fit on its scores, 3-fold CV on the training calls)
        # turns its scores into probabilities that can be averaged and thresholded.
        base = CalibratedClassifierCV(LinearSVC(C=cfg.get("svm_C", 0.5), class_weight="balanced"),
                                      method="sigmoid", cv=3)
    else:
        raise ValueError(f"unknown clf {cfg['clf']!r}")
    steps = [feats]
    if cfg.get("svd"):
        # Truncated SVD on TF-IDF (latent semantic analysis, the sparse-matrix form of PCA):
        # projects documents onto the top-k singular directions so words used in similar
        # contexts share components; rows are re-normalized to unit length afterwards.
        steps += [TruncatedSVD(n_components=cfg["svd"], random_state=0), Normalizer(copy=False)]
    return make_pipeline(*steps, OneVsRestClassifier(base))


class DispatherModel:
    def __init__(self, cfg=None, thresholds=None):
        self.cfg = {**DEFAULT, **(cfg or {})}
        self.labels = list(LABELS)
        self.thresholds = dict(thresholds) if thresholds else {l: 0.5 for l in LABELS}
        self.pipe = None

    def fit(self, texts, Y):
        X = [prep_text(t, self.cfg["text"]) for t in texts]
        self.pipe = build_pipeline(self.cfg).fit(X, np.asarray(Y))
        return self

    def predict_proba(self, texts):
        mode = self.cfg["text"]
        whole = self.pipe.predict_proba([prep_text(t, mode) for t in texts])
        if self.cfg["scoring"] == "whole":
            return whole
        if self.cfg["scoring"] != "chunks":
            raise ValueError(f"unknown scoring {self.cfg['scoring']!r}")
        # Chunk the raw call (so windows keep their dispatcher context for line
        # counting), then prep each window the same way as training text.
        all_chunks, owner = [], []
        for i, t in enumerate(texts):
            cs = chunks_of(t, self.cfg["chunk_lines"], self.cfg["chunk_step"])
            all_chunks += [prep_text(c, mode) for c in cs]
            owner += [i] * len(cs)
        cp = self.pipe.predict_proba(all_chunks)
        out = whole.copy()
        np.maximum.at(out, np.asarray(owner), cp)
        return out

    def predict(self, texts, proba=None):
        proba = self.predict_proba(texts) if proba is None else proba
        th = np.array([self.thresholds[l] for l in self.labels])
        return (proba >= th).astype(int)

    def label_names(self, texts):
        """List of label-name lists, with general_update when nothing else fires."""
        P = self.predict(texts)
        out = []
        for row in P:
            names = [l for l, v in zip(self.labels, row) if v]
            out.append(names or ["general_update"])
        return out


class DispatherEnsemble(DispatherModel):
    """Average the probabilities of several setups (see ENSEMBLE_SETUPS).

    Used when held-out AI calls can't reliably tell which single setup will do
    best on real calls: averaging avoids picking one and is usually at least as
    good as the typical member. Same interface as DispatherModel.
    """

    def __init__(self, cfgs=None, thresholds=None):
        super().__init__({}, thresholds)
        self.cfgs = [dict(c) for c in (cfgs or ENSEMBLE_SETUPS)]
        self.cfg = {"ensemble": self.cfgs}
        self.members = []

    def fit(self, texts, Y):
        self.members = [DispatherModel(c).fit(texts, Y) for c in self.cfgs]
        return self

    def predict_proba(self, texts):
        return np.mean([m.predict_proba(texts) for m in self.members], axis=0)


# Every text / features / scoring combination except full text with word+char
# chunks (the slowest one); the same seven setups model/train_ensemble.py was
# validated with.
ENSEMBLE_SETUPS = [
    {"text": "full", "features": "word", "scoring": "whole"},
    {"text": "caller_only", "features": "word", "scoring": "whole"},
    {"text": "caller_only", "features": "word+char", "scoring": "whole"},
    {"text": "caller_only", "features": "word", "scoring": "chunks"},
    {"text": "full", "features": "word+char", "scoring": "whole"},
    {"text": "caller_only", "features": "word+char", "scoring": "chunks"},
    {"text": "full", "features": "word", "scoring": "chunks"},
]


# ---------------------------------------------------------------- thresholds
def tune_thresholds(Y, proba, grid=THRESHOLD_GRID):
    """Per label, the threshold with the best F1 on (Y, proba). Labels with no
    positives keep 0.5. Ties go to the higher threshold (fewer false alarms)."""
    Y = np.asarray(Y)
    th = {}
    for i, l in enumerate(LABELS):
        if Y[:, i].sum() == 0:
            th[l] = 0.5
            continue
        f = np.array([f1_score(Y[:, i], proba[:, i] >= t, zero_division=0) for t in grid])
        best = np.flatnonzero(f == f.max())[-1]
        th[l] = float(grid[best])
    return th


def bayes_threshold(miss_cost, false_alarm_cost=1.0):
    """Bayes minimum-risk cutoff for calibrated probabilities (Bayesian decision theory):
    say yes when p * miss_cost > (1 - p) * false_alarm_cost, i.e. p > fa / (fa + miss)."""
    return false_alarm_cost / (false_alarm_cost + miss_cost)


def tune_thresholds_cost(Y, proba, miss_cost, false_alarm_cost=1.0, grid=THRESHOLD_GRID):
    """Per label, the threshold with the lowest total cost (misses * miss_cost[label] +
    false alarms * false_alarm_cost) on (Y, proba). This is the empirical version of
    bayes_threshold, used because the probabilities are not calibrated for real calls.
    Ties go to the higher threshold."""
    Y = np.asarray(Y)
    th = {}
    for i, l in enumerate(LABELS):
        if Y[:, i].sum() == 0:
            th[l] = 0.5
            continue
        y = Y[:, i].astype(bool)
        cost = np.array([miss_cost[l] * np.sum(y & (proba[:, i] < t)) +
                         false_alarm_cost * np.sum(~y & (proba[:, i] >= t)) for t in grid])
        best = np.flatnonzero(cost == cost.min())[-1]
        th[l] = float(grid[best])
    return th


ENSEMBLE_SVM_SETUPS = [
    {"text": "caller_only", "features": "word", "scoring": "whole", "clf": "svm"},
    {"text": "caller_only", "features": "word+char", "scoring": "whole", "clf": "svm"},
    {"text": "caller_only", "features": "word", "scoring": "chunks", "clf": "svm"},
    {"text": "full", "features": "word", "scoring": "chunks", "clf": "svm"},
]


# ---------------------------------------------------------------- save / load
def save(model, path):
    d = {"cfg": model.cfg, "thresholds": model.thresholds, "labels": model.labels}
    if isinstance(model, DispatherEnsemble):
        d["members"] = [{"cfg": m.cfg, "pipe": m.pipe} for m in model.members]
    else:
        d["pipe"] = model.pipe
    joblib.dump(d, path)
    with open(os.path.splitext(path)[0] + "_thresholds.json", "w", encoding="utf-8") as f:
        json.dump({"cfg": model.cfg, "thresholds": model.thresholds}, f, indent=2)


def load(path):
    d = joblib.load(path)
    if "members" in d:
        m = DispatherEnsemble([x["cfg"] for x in d["members"]], d["thresholds"])
        for x in d["members"]:
            mm = DispatherModel(x["cfg"])
            mm.pipe = x["pipe"]
            m.members.append(mm)
    else:
        m = DispatherModel(d["cfg"], d["thresholds"])
        m.pipe = d["pipe"]
    m.labels = d["labels"]
    return m
