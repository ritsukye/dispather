"""Tiny text-based labeling tool for the real 911 calls.

Works in Colab (uses input()) and locally. Each answer is appended to the
labeler's own CSV right away, so you can stop any time and pick up later.
"""
import csv
import os
from datetime import datetime, timezone

LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]
KEYS = {"p": "police", "s": "social_services", "f": "fire",
        "m": "medical", "t": "traffic", "g": "general_update"}
COLUMNS = ["call_id", "labeler"] + LABELS + ["unsure", "notes", "guide_version", "labeled_at"]

HELP = """Type the letters for every label that applies, then Enter:
  p = police   s = social_services   f = fire
  m = medical  t = traffic           g = general_update
  n = none of these       add ? if you're unsure (e.g. "pm?")
  Optional note after a slash:  pm / caller was shot, ambulance sent
  skip = come back later    q = quit (everything so far is saved)"""


def call_text(messages):
    """Turn the Hugging Face `messages` list into readable dialogue."""
    lines = []
    for m in messages:
        who = "Dispatcher" if m.get("role") == "assistant" else "Caller"
        lines.append(f"{who}: {m.get('content') or ''}")
    return "\n".join(lines)


def parse_answer(answer):
    """'pm? / note' -> ({'police':1,'medical':1,...}, unsure=1, note). Raises ValueError."""
    code, _, note = answer.partition("/")
    code = code.strip().lower().replace(" ", "").replace(",", "")
    unsure = int("?" in code)
    code = code.replace("?", "")
    if not code:
        raise ValueError("no labels typed")
    if code == "n":
        chosen = set()
    else:
        bad = [c for c in code if c not in KEYS]
        if bad:
            raise ValueError(f"unknown letter(s): {''.join(bad)}")
        chosen = {KEYS[c] for c in code}
    return {l: int(l in chosen) for l in LABELS}, unsure, note.strip()


def already_labeled(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {int(r["call_id"]) for r in csv.DictReader(f)}


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)


def label_calls(calls, out_path, labeler, guide_version, start=0, end=None,
                ask=input, show=print):
    """calls: list of `messages` lists (index = call_id). Labels calls[start:end]."""
    end = len(calls) if end is None else min(end, len(calls))
    done = already_labeled(out_path)
    todo = [i for i in range(start, end) if i not in done]
    show(f"{len(todo)} calls left in {start}-{end - 1} for {labeler}. Saving to {out_path}\n")
    show(HELP)
    for n, i in enumerate(todo, 1):
        show("\n" + "=" * 70 + f"\nCALL {i}   ({n} of {len(todo)})\n" + "=" * 70)
        show(call_text(calls[i]))
        while True:
            ans = ask("\nLabels> ").strip()
            if ans.lower() == "q":
                show("Stopped. Your labels are saved.")
                return
            if ans.lower() == "skip":
                break
            try:
                labels, unsure, note = parse_answer(ans)
            except ValueError as e:
                show(f"  ! {e}. Try again (letters p s f m t g, or n).")
                continue
            append_row(out_path, {"call_id": i, "labeler": labeler, **labels,
                                  "unsure": unsure, "notes": note,
                                  "guide_version": guide_version,
                                  "labeled_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
            show("  saved: " + (", ".join(l for l in LABELS if labels[l]) or "(none)")
                 + ("  [unsure]" if unsure else ""))
            break
    show("\nAll calls in your range are labeled.")
