"""Make a review spreadsheet of AI practice calls for a human checker, and read it back.

    python synthetic/review_sheet.py make  CALLS_CSV OUT_XLSX [--n 60] [--seed 3]
    python synthetic/review_sheet.py apply CALLS_CSV REVIEWED_XLSX OUT_CSV

make   picks one call per scenario, spread over the label combinations, and
       writes an .xlsx with the transcript, the proposed labels, and columns
       for the reviewer: "Labels right?", corrected labels, "Sounds real?",
       notes. An Instructions sheet comes first.
apply  reads the filled-in sheet. Where the reviewer said the labels are
       wrong, it sets the corrected labels on every call of that scenario
       (all variants share the scenario's labels); scenarios marked
       "Drop" are removed. Writes OUT_CSV with review columns added.
"""
import argparse
import os

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]
SHORT = {"police": "Police", "social_services": "Social services", "fire": "Fire", "medical": "Medical",
         "traffic": "Traffic", "general_update": "General update"}
# How many scenarios to sample per label combination (scaled to --n).
WEIGHTS = {"police": 12, "social_services": 12, "police+social_services": 14, "social_services+medical": 5,
           "police+medical": 5, "police+social_services+medical": 4, "medical": 6, "(none)": 2}

INSTRUCTIONS = [
    ("What this is", "These are AI-written practice calls used to TRAIN the model. Your check tells us whether "
                     "the labels the AI gave them are right, and whether they sound like real 911 calls."),
    ("Which rules", "Use the same labeling guide as the real calls (labeling/GUIDE.md): which responder groups "
                    "would need to know about or act on this call? Pick every label that applies."),
    ("Step 1", "Read the transcript (column D). Then look at the proposed labels (column E)."),
    ("Step 2", "Column F, 'Labels right?': pick Yes, No, or Drop (the call makes no sense / is unusable)."),
    ("Step 3", "Only if you picked No: in columns G-L put 1 for every label the call SHOULD have and 0 for the "
               "rest. Leave them blank when the labels are right."),
    ("Step 4", "Column M, 'Sounds real?': Yes, Somewhat or No. Column N: any note, especially why you changed "
               "a label or what sounds fake."),
    ("Tricky cases", "Overdose = medical + social services. Suicidal talk with no injury = social services "
                     "(+ police if there is a weapon or threat to others). Domestic violence now = police "
                     "(+ social services if kids are involved or the caller asks for support; + medical if "
                     "anyone is hurt). Person acting strangely, not violent = social services only."),
    ("Focus", "This batch is about telling POLICE apart from SOCIAL SERVICES. Many calls are deliberately "
              "tricky: scared or crying callers with a plain crime (police only), or odd behavior with no "
              "threat (social services only). Please be strict about those two labels."),
    ("Time", "About 1 to 2 minutes per call. You don't have to finish in one sitting; save as you go."),
    ("When done", "Save the file with the same name and send it back. Don't change columns A-E."),
]


def make(calls_csv, out_xlsx, n, seed):
    df = pd.read_csv(calls_csv)
    one = df.groupby("template", sort=False).head(1)
    total = sum(WEIGHTS.values())
    picks = []
    for combo, w in WEIGHTS.items():
        pool = one[one.combo == combo]
        k = min(len(pool), max(1, round(n * w / total)))
        picks.append(pool.sample(k, random_state=seed))
    pick = pd.concat(picks).sample(frac=1, random_state=seed).head(n).reset_index(drop=True)

    wb = Workbook()
    ins = wb.active
    ins.title = "Instructions"
    ins.column_dimensions["A"].width = 16
    ins.column_dimensions["B"].width = 110
    ins.append(["Practice call review", ""])
    ins["A1"].font = Font(bold=True, size=14)
    for k, v in INSTRUCTIONS:
        ins.append([k, v])
    for row in ins.iter_rows(min_row=2):
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
        row[0].alignment = Alignment(vertical="top")

    ws = wb.create_sheet("Review")
    head = ["#", "call_id", "scenario", "Transcript", "Proposed labels", "Labels right?"] + \
           [SHORT[l] for l in LABELS] + ["Sounds real?", "Notes"]
    ws.append(head)
    widths = [5, 22, 10, 90, 22, 14] + [10] * 6 + [13, 40]
    for i, w in enumerate(widths):
        ws.column_dimensions[ws.cell(1, i + 1).column_letter].width = w
    gray = PatternFill("solid", fgColor="EEEEEE")
    fill_in = PatternFill("solid", fgColor="FFF7D6")
    for c in ws[1]:
        c.font = Font(bold=True)
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for i, r in pick.iterrows():
        proposed = " + ".join(SHORT[l] for l in LABELS if r[l]) or "None"
        ws.append([i + 1, r["id"], r["template"], r["text"], proposed, None] + [None] * 6 + [None, None])
        row = i + 2
        ws.row_dimensions[row].height = 300
        for col in range(1, 15):
            cell = ws.cell(row, col)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            cell.fill = gray if col <= 5 else fill_in
    last = len(pick) + 1
    dv_ok = DataValidation(type="list", formula1='"Yes,No,Drop"', allow_blank=True)
    dv_01 = DataValidation(type="list", formula1='"1,0"', allow_blank=True)
    dv_real = DataValidation(type="list", formula1='"Yes,Somewhat,No"', allow_blank=True)
    for dv in (dv_ok, dv_01, dv_real):
        ws.add_data_validation(dv)
    dv_ok.add(f"F2:F{last}")
    dv_01.add(f"G2:L{last}")
    dv_real.add(f"M2:M{last}")
    ws.freeze_panes = "E2"
    wb.save(out_xlsx)
    print(f"Wrote {out_xlsx}: {len(pick)} calls")
    print(pick.combo.value_counts().to_string())


def apply(calls_csv, reviewed_xlsx, out_csv):
    df = pd.read_csv(calls_csv)
    rv = pd.read_excel(reviewed_xlsx, sheet_name="Review")
    df["reviewed"], df["review_changed"], df["review_note"] = 0, 0, ""
    drop = set()
    for _, r in rv.iterrows():
        verdict = str(r["Labels right?"]).strip().lower()
        if verdict in ("", "nan"):
            continue
        mask = df.template == r["scenario"]
        df.loc[mask, "reviewed"] = 1
        df.loc[mask, "review_note"] = "" if pd.isna(r["Notes"]) else str(r["Notes"])
        if verdict == "drop":
            drop.add(r["scenario"])
        elif verdict == "no":
            new = {l: int(r[SHORT[l]]) if not pd.isna(r[SHORT[l]]) else 0 for l in LABELS}
            for l, v in new.items():
                df.loc[mask, l] = v
            df.loc[mask, "combo"] = "+".join(l for l in LABELS if new[l]) or "(none)"
            df.loc[mask, "review_changed"] = 1
    df = df[~df.template.isin(drop)]
    df.to_csv(out_csv, index=False)
    print(f"Reviewed {rv['Labels right?'].notna().sum()} scenarios: "
          f"{(rv['Labels right?'].astype(str).str.lower() == 'no').sum()} relabeled, {len(drop)} dropped. Wrote {out_csv}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("calls_csv")
    m.add_argument("out_xlsx")
    m.add_argument("--n", type=int, default=60)
    m.add_argument("--seed", type=int, default=3)
    a_ = sub.add_parser("apply")
    a_.add_argument("calls_csv")
    a_.add_argument("reviewed_xlsx")
    a_.add_argument("out_csv")
    a = ap.parse_args()
    if a.cmd == "make":
        make(a.calls_csv, a.out_xlsx, a.n, a.seed)
    else:
        apply(a.calls_csv, a.reviewed_xlsx, a.out_csv)


if __name__ == "__main__":
    main()
