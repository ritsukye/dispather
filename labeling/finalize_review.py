"""Turn a human-reviewed AI-assisted proposal file into a normal labels file.

The reviewed CSV is the one made for AI-assisted annotation
(e.g. data/proposed_labels_divya_50-283.csv) after the reviewer has filled in:

    review_status   approved | edited | skip (blank = not reviewed yet)
    final_codes     only for "edited": labeler codes such as "pm" or "s?" or "n"
    reviewer_notes  optional

Only approved/edited rows are written. Output rows use the same columns as
labeler.py, so they can be merged with labels_<name>.csv later. The script
never overwrites: it refuses if the output file already exists, and it refuses
calls outside --start/--end so another person's range can't be touched.

    python labeling/finalize_review.py data/proposed_labels_divya_50-283.csv \
        data/labels_divya_50-283_reviewed.csv --labeler divya --start 50 --end 284
"""
import argparse
import csv
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from labeling.labeler import COLUMNS, LABELS, parse_answer  # noqa: E402

DONE = {"approved", "edited"}


def finalize(reviewed_path, out_path, labeler, start, end):
    if os.path.exists(out_path):
        raise SystemExit(f"{out_path} already exists; pick a new name (this script never overwrites).")
    with open(reviewed_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    out, problems, pending = [], [], 0
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in rows:
        cid = int(r["call_id"])
        status = (r.get("review_status") or "").strip().lower()
        if not start <= cid < end:
            problems.append(f"call {cid}: outside {start}-{end - 1}")
            continue
        if status not in DONE:
            pending += 1
            continue
        code = (r.get("final_codes") or "").strip() if status == "edited" else r["proposed_codes"]
        if not code:
            problems.append(f"call {cid}: status 'edited' but final_codes is empty")
            continue
        try:
            labels, unsure, _ = parse_answer(code)
        except ValueError as e:
            problems.append(f"call {cid}: {e}")
            continue
        note = (r.get("reviewer_notes") or "").strip()
        out.append({"call_id": cid, "labeler": labeler, **labels, "unsure": unsure,
                    "notes": f"[AI-assisted, {status} by {labeler}] {note}".strip(),
                    "guide_version": r.get("guide_version") or "v1", "labeled_at": now})

    if problems:
        raise SystemExit("Nothing written. Fix these first:\n  " + "\n  ".join(problems))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(sorted(out, key=lambda x: x["call_id"]))
    print(f"Wrote {len(out)} reviewed rows to {out_path}; {pending} still unreviewed.")
    for l in LABELS:
        print(f"  {l}: {sum(r[l] for r in out)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reviewed_csv")
    ap.add_argument("out_csv")
    ap.add_argument("--labeler", required=True)
    ap.add_argument("--start", type=int, required=True, help="first call_id allowed")
    ap.add_argument("--end", type=int, required=True, help="one past the last call_id allowed")
    a = ap.parse_args()
    finalize(a.reviewed_csv, a.out_csv, a.labeler, a.start, a.end)
