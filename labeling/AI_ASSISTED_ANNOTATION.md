# AI-assisted annotation of calls 50–283 (Divya's range)

This file explains how the AI-assisted proposals for calls 50–283 were made,
how they are reviewed, and what they can and can't be trusted for. Read it
together with [`GUIDE.md`](GUIDE.md), which still defines every label.

## Who labels what

| Calls | Annotator | Method |
|---|---|---|
| 0–49 | Divya and Sarah, then consensus | Both labeled on their own, then settled disagreements (`labels_consensus_v2.csv`) |
| 50–283 | Divya | **AI-assisted human annotation** (this document) |
| 284–517 | Sarah | Manual human annotation (not touched by this process) |

## What "AI-assisted" means here

An AI assistant (Claude, a large language model) read each transcript and
**proposed** labels. It does not make the final labels. A call gets a reference
label only after Divya reads the transcript herself and approves or edits the
proposal. Each final row records this in its `notes` field
(`[AI-assisted, approved by divya]` or `[AI-assisted, edited by divya]`).

## Keeping the test set clean (no leakage)

The real calls are the **test set**, so their labels must not depend on the model being tested.

- **No classifier output was used.** The TF-IDF + logistic regression baseline
  (`baseline/`) wasn't run, imported or consulted. Its predictions, scores and
  thresholds played no part in any proposal.
- **No synthetic training data was used** to decide labels. The only inputs were
  the transcript text, `GUIDE.md` (v1) and the 0–49 consensus labels and notes.
- **Proposals live in separate files** whose names don't match `labels_*.csv`
  (`data/proposed_labels_divya_50-283.csv` and the `_review.xlsx` workbook). The
  baseline notebook loads `labels_*.csv` from the data folder, so a proposal
  can't be loaded as a reference label by accident.
- **Sarah's range (284–517) was not read, labeled or changed**, and no existing
  label file, dataset or model file was changed.
- Like every other label file, the proposal files sit in the git-ignored `data/` folder.

When reporting results, keep three things apart: (1) reference labels (human
consensus or human-approved), (2) AI proposals (an annotation aid, never used
as ground truth unless approved), and (3) model predictions.

## How the proposals were made

1. **Source.** `spikecodes/911-call-transcripts` at the pinned revision in
   `config.yaml` (518 rows; `call_id` = row number). The index was checked against
   the GUIDE's worked example (call 1).
2. **Calibration.** Before labeling, the assistant read `GUIDE.md`, the 0–49
   consensus file (including its "Recommended:" reasoning notes) and both
   annotators' 0–49 files, and used their conventions (listed below).
3. **Batches.** Calls were read in full, dispatcher and caller turns together,
   in eight batches (50–79, 80–109, …, 260–283). Each call got:
   - suggested labels in labeler codes (`p s f m t g`, `n` = none, `?` = unsure);
   - a short, **non-graphic** summary of what happens on the call (violent or
     medical details are left out on purpose);
   - an `unsure` flag and a **reason** whenever the guide or consensus didn't
     clearly settle a label.
4. **Checks.** Every call in 50–283 has exactly one proposal, every code is
   valid, and every flagged call has a written reason.

### Conventions used (from GUIDE.md and the 0–49 consensus)

- Label the **whole call**, including later turns and compiled follow-up calls.
- Count only needs the call **shows**. No `m` just because someone *could* be hurt (consensus #25).
- Officers backing up a purely medical call doesn't add `p` (consensus #37).
- Break-in or burglary with no injury → `p` only (consensus #39, #44, #47).
- Fire responding next to EMS → `f` + `m`, flagged, as in consensus #6, #8, #19.
  (The first pass missed this in 15 calls: 62, 84, 90, 119, 135, 141, 163, 174, 192,
  195, 203, 223, 248, 249, 269. They were corrected afterwards. A passing mention of
  the fire department, such as a greeting, doesn't count.)
- People trapped in a fire → treated as a shown casualty need (consensus #48). Calls where this is the only reason for `m` are flagged.
- Overdose / substance emergency → `m` + `s` (GUIDE).
- Suicidal person with a weapon → `s` + `p` (GUIDE). Strange behavior that is threatening → `p` + `s`; not threatening → `s`.
- Domestic violence with children involved → adds `s` (GUIDE; consensus #43, #49). This is applied less certainly when children are only present nearby, so those calls are flagged.
- `g` only when a caller calls back, or relays new information, about an incident already reported. A pile of separate first reports of the same event is **not** `g`. (There is no `g` in 0–49, so every `g` proposal deserves a look.)
- Minor disputes where an officer is sent → `p`, flagged (consensus #4).

### Recurring judgement calls for the team to discuss

These came up often and aren't settled by GUIDE v1. They're **flagged, not decided**:

1. **Victims who are clearly dead.** `m` was kept (dispatchers still treat them as
   patients) but flagged "m only to confirm death". The team should pick one rule.
2. **Water rescue, entrapment, rail and aircraft crashes.** `f` was assumed for
   water rescue and aircraft crashes, and left off for rail injuries.
3. **Reckless or wrong-way drivers.** `t` per the GUIDE, with `p` added and flagged
   when impairment or a chase is involved.
4. **Calls with nothing to send** (non-emergencies, an animal stuck, a hospital-care
   complaint, open lines). Mostly `n`, flagged where a label could be argued.
5. **Compiled transcripts.** Some rows join several 911 calls together, so
   labeling the whole row can add labels.

If the team turns any of these into a rule, GUIDE.md says to agree on it
together, bump the version and relabel the affected calls. The `uncertainty_reason`
column makes those calls easy to find.

## Files

| File | What it is | In git? |
|---|---|---|
| `data/proposed_labels_divya_50-283.csv` | One row per call: proposed codes, 0/1 label columns, `unsure`, `summary`, `uncertainty_reason`, plus blank `review_status`, `final_codes`, `reviewer_notes` | No (`data/` is ignored) |
| `data/proposed_labels_divya_50-283_review.xlsx` | The same content as a workbook: how-to, flagged calls first, all calls, label counts | No |
| `labeling/finalize_review.py` | Turns the reviewed CSV into a **new** labels file in the usual format | Yes |
| `labeling/AI_ASSISTED_ANNOTATION.md` | This document | Yes |

## Review workflow (for Divya)

1. Open the workbook. Start with the **Flagged** sheet, then go through the rest.
2. For each call, read the transcript (e.g. in `notebooks/label_real_calls.ipynb`)
   before looking at the proposal, then set `review_status`:
   `approved`, `edited` (and fill in `final_codes`, e.g. `pm?`), or `skip`.
3. Save the sheet as CSV and run:

   ```
   python labeling/finalize_review.py reviewed.csv data/labels_divya_50-283_reviewed.csv \
       --labeler divya --start 50 --end 284
   ```

   The script writes only approved/edited rows. It stops with an error if the
   output exists, if a call is outside 50–283, or if a code is invalid. It never
   changes `labels_divya.csv` or any other existing file. Merging the reviewed rows
   into the main label file is a separate, deliberate step for the team.

## Limitations

- **The AI can be wrong.** It can misread garbled, fragmented or mis-transcribed
  speech (e.g. "fire" where "fight" was meant), miss a turn late in a long call, or
  mix up who did what when several calls are joined together.
- **Anchoring bias.** Seeing a proposal first can pull the reviewer toward it,
  especially on borderline calls. Reading the transcript before the proposal,
  and paying closest attention to flagged calls, helps but doesn't remove this.
- **Unequal methods across ranges.** 50–283 (AI-assisted) and 284–517 (manual)
  were labeled differently, which could differ systematically (e.g. the AI may
  apply `s` or `g` rules more or less literally). Only 0–49 has two independent
  annotators, so agreement can't be measured on the split ranges. It is worth
  having both people label a small random sample from each range on their own,
  then compare.
- **Flag rate.** 110 of 234 proposals (47%) are flagged, compared with 13 of 50 in
  the consensus. The flags are meant to be generous. They show where the guide is
  unclear, not where the AI was guessing at random.
- **Prior knowledge.** Some calls are well-known public incidents, so the model
  may have background knowledge beyond the transcript. Proposals were meant to
  rely only on the transcript, but this can't be guaranteed.
- **Summaries are short on purpose.** They help with navigation and leave detail
  out. They are not a substitute for the transcript.
- **The model's own biases.** Language models can carry social biases (for
  example in how crisis or mental-health language is read), which could shift
  `s` and `p` labels.

## How to describe this in the report

> Calls 0–49 were labeled independently by both annotators and settled by
> consensus. Calls 50–283 were labeled by one annotator with AI assistance: a
> large language model proposed labels, short summaries and uncertainty flags
> from the transcript text, the labeling guide and the consensus examples, and
> the annotator reviewed and approved or corrected every call. Calls 284–517 were
> labeled manually by the other annotator. The classifier being evaluated was
> never used to make or check reference labels.
