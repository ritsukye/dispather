"""Merge the hand-label files into one clean evaluation set for the 518 real calls.

Usage (Colab or local):
    python eval/build_eval_set.py DATA_DIR

DATA_DIR is the Drive data folder (or local data/). The label files to merge
and which calls each one covers are listed under `eval_set` in config.yaml.
Writes, next to the inputs:
    labels_eval_v1.csv        one row per call, the test labels
    eval_set_report.md        coverage, label counts, and warnings to look at

The script stops with an error on anything that would make the test set wrong
(a missing or duplicated call, a non 0/1 label, a call outside its file's
range). Rule checks against labeling/GUIDE.md are only warnings: the labels
are never changed here.
"""
import os
import re
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
LABELS = CFG["labels"]
CODES = {"p": "police", "s": "social_services", "f": "fire",
         "m": "medical", "t": "traffic", "g": "general_update"}
N_CALLS = CFG["eval_set"]["n_calls"]

# Soft checks from GUIDE.md "Rules for tricky cases". (pattern in the note, labels expected)
RULES = [
    (r"overdos|heroin|fentanyl|narcan", {"medical", "social_services"}, "Overdose = medical + social_services"),
    (r"suicid|kill (?:him|her)self|end it all", {"social_services"}, "Suicidal talk = social_services"),
    (r"(?:car|vehicle|road|highway|interstate|freeway) (?:crash|collision)|pile-?up|hit-and-run|wrong-way|drunk driv",
     {"traffic"}, "Crash / road hazard = traffic"),
    (r"\bon fire|house fire|(?:car|apartment|kitchen|brush) fire|smoke|gas leak|explosion|burning", {"fire"}, "Fire / smoke / gas = fire"),
    (r"fire (?:crew|department|dept|truck|engine)s?(?! not)|police and fire", {"fire"},
     "Fire dept sent (consensus calls 6/8/14 add fire even when assisting EMS)"),
    (r"(?:was|been|got|is|are|were) (?:shot|stabbed)|bleeding|unconscious|not breathing|\bcpr\b", {"medical"}, "Injury = medical"),
    (r"called earlier|update on|calling back", {"general_update"}, "Callback = general_update"),
]


def codes_to_labels(codes):
    codes = str(codes).strip().lower()
    return {CODES[c] for c in codes if c in CODES}


def load_source(data_dir, src):
    path = os.path.join(data_dir, src["file"])
    if not os.path.exists(path):
        raise SystemExit(f"Missing label file: {path}")
    df = pd.read_csv(path)
    missing = [c for c in ["call_id"] + LABELS + ["unsure"] if c not in df.columns]
    if missing:
        raise SystemExit(f"{src['file']}: missing columns {missing}")

    # Files from the "proposed labels" review flow: if a reviewer filled in
    # final_codes, that overrides the proposal; rejected rows are an error.
    if "final_codes" in df.columns:
        has_final = df["final_codes"].notna() & (df["final_codes"].astype(str).str.strip() != "")
        for i in df.index[has_final]:
            chosen = codes_to_labels(df.at[i, "final_codes"])
            for l in LABELS:
                df.at[i, l] = int(l in chosen)
        df["reviewed"] = has_final | df.get("review_status", pd.Series("", index=df.index)).fillna("").astype(str).str.lower().isin(["accepted", "approved", "ok"])
        if "proposed_codes" in df.columns:
            bad = [int(r.call_id) for r in df[~has_final].itertuples()
                   if codes_to_labels(r.proposed_codes) != {l for l in LABELS if getattr(r, l) == 1}]
            if bad:
                raise SystemExit(f"{src['file']}: proposed_codes disagree with the 0/1 columns for calls {bad}")
    else:
        df["reviewed"] = src.get("human", False)

    if "notes" not in df.columns:
        df["notes"] = ""
    if "summary" in df.columns:  # proposed-labels files keep the description in `summary`
        df["notes"] = df["summary"].fillna("")
    if "uncertainty_reason" in df.columns:
        reason = df["uncertainty_reason"].fillna("").astype(str)
        df["notes"] = df["notes"].astype(str) + reason.where(reason == "", " | unsure: " + reason)

    lo, hi = src["calls"]
    out_of_range = df[(df.call_id < lo) | (df.call_id > hi)].call_id.tolist()
    if out_of_range:
        raise SystemExit(f"{src['file']}: calls {out_of_range} are outside its range {lo}-{hi}")
    dupes = df[df.call_id.duplicated()].call_id.tolist()
    if dupes:
        raise SystemExit(f"{src['file']}: duplicated calls {dupes}")
    gaps = sorted(set(range(lo, hi + 1)) - set(df.call_id))
    if gaps:
        raise SystemExit(f"{src['file']}: calls {gaps} are missing from its range {lo}-{hi}")
    for c in LABELS + ["unsure"]:
        vals = set(df[c].dropna().unique())
        if df[c].isna().any() or not vals <= {0, 1}:
            raise SystemExit(f"{src['file']}: column {c} must be 0/1, found {sorted(vals)}")
    if "guide_version" in df.columns:
        versions = set(df.guide_version.dropna().astype(str))
        if versions != {CFG["guide_version"]}:
            raise SystemExit(f"{src['file']}: guide_version {versions}, expected {CFG['guide_version']}")

    df["source"] = src["source"]
    df["labeled_by"] = df["labeler"] if "labeler" in df.columns else src["source"]
    return df[["call_id"] + LABELS + ["unsure", "reviewed", "source", "labeled_by", "notes"]]


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in r]) + " |")
    return "\n".join(lines)


def rule_warnings(ev):
    warns = []
    for pattern, expected, rule in RULES:
        hit = ev[ev.notes.fillna("").str.contains(pattern, case=False, regex=True)]
        for r in hit.itertuples():
            missing = [l for l in expected if getattr(r, l) == 0]
            if missing:
                warns.append((int(r.call_id), r.source, rule, ", ".join(missing), str(r.notes)[:110]))
    return warns


def build(data_dir):
    parts = [load_source(data_dir, s) for s in CFG["eval_set"]["sources"]]
    ev = pd.concat(parts, ignore_index=True).sort_values("call_id").reset_index(drop=True)
    if ev.call_id.tolist() != list(range(N_CALLS)):
        missing = sorted(set(range(N_CALLS)) - set(ev.call_id))
        dupes = ev[ev.call_id.duplicated()].call_id.tolist()
        raise SystemExit(f"Eval set must cover calls 0-{N_CALLS - 1} once. Missing {missing}, duplicated {dupes}")
    ev["n_labels"] = ev[LABELS].sum(axis=1)
    ev["guide_version"] = CFG["guide_version"]

    out = os.path.join(data_dir, CFG["eval_set"]["output"])
    ev.to_csv(out, index=False)

    # ---- report
    by_src = ev.groupby("source", sort=False)
    counts = pd.DataFrame({
        "calls": by_src.size(),
        "human reviewed": by_src.reviewed.sum().astype(int),
        "unsure": by_src.unsure.sum(),
        "no label": by_src.apply(lambda d: int((d.n_labels == 0).sum()), include_groups=False),
    })
    rates = (by_src[LABELS].mean() * 100).round(0).astype(int).astype(str) + "%"
    totals = ev[LABELS].sum().to_frame("calls").T
    combos = ev[LABELS].apply(lambda r: "+".join(l for l in LABELS if r[l]) or "(none)", axis=1).value_counts().head(15)

    # Labels whose rate differs a lot between labelers (same guide, so a big gap
    # usually means a convention difference, e.g. fire assisting EMS).
    gaps = []
    for l in LABELS:
        r = by_src[l].mean()
        if r.max() - r.min() >= 0.07:
            gaps.append(f"- **{l}**: " + ", ".join(f"{s} {v:.0%}" for s, v in r.items()))

    warns = rule_warnings(ev)
    lines = [
        f"# Eval set report ({CFG['eval_set']['output']})",
        "",
        f"{len(ev)} real calls, every call 0-{N_CALLS - 1} exactly once. All labels are 0/1 and guide {CFG['guide_version']}.",
        "",
        "## Where the labels came from", "", md(counts), "",
        "## Label counts", "", md(totals), "",
        "## Label rate by source", "", md(rates), "",
        "## Most common label combinations", "", md(combos.to_frame("calls")), "",
        "## Things to look at (warnings, labels were not changed)", "",
    ]
    lines += (["Label rates that differ by 7+ points between sources:", ""] + gaps + [""]) if gaps else ["No big label-rate gaps between sources.", ""]
    if warns:
        lines += [f"{len(warns)} calls whose notes suggest a label that isn't set (from GUIDE.md rules; many are fine, e.g. a crash that is not on a road):", "",
                  "| call | source | rule | missing | note |", "|---|---|---|---|---|"]
        lines += [f"| {c} | {s} | {r} | {m} | {n.replace('|', '/')} |" for c, s, r, m, n in warns]
    else:
        lines.append("No rule warnings.")
    report = os.path.join(data_dir, "eval_set_report.md")
    open(report, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"Wrote {out} ({len(ev)} calls) and {report} ({len(warns)} warnings)")
    return ev


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else CFG["paths"]["local_data_dir"])
