"""Write AI-generated practice 911 calls for TRAINING, with Claude.

Usage (needs ANTHROPIC_API_KEY, or a credential from `ant auth login`):
    python synthetic/generate_ai_calls.py OUT_CSV [--n 2000] [--workers 6] [--dry-run]

How it works
- A fixed plan (seeded, so re-runs are identical) says how many calls to write
  for each label combination (COMBOS) and gives every call its own random
  caller, setting, length and style (VARIETY). The combination weights are a
  hand-picked mix: common real-world combos get more calls, but rare labels
  (social_services, traffic, general_update, none) get enough to learn from.
- Each API request asks for one batch of BATCH_SIZE calls that need exactly one
  label combination. The labels come from the plan, and the prompt includes
  labeling/GUIDE.md so the calls follow the same rules as the hand labels.
- Each finished batch is appended to OUT_CSV right away. If the run stops,
  run the same command again and it continues with the batches still missing.
- The real 911 calls are never sent to the model, so the test set can't leak
  into training.

Output columns: id, template (= batch id, use it to group rows in CV),
text, police..general_update, combo, summary, model.
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, "config.yaml"), encoding="utf-8"))
LABELS = CFG["labels"]
GUIDE = open(os.path.join(ROOT, "labeling", "GUIDE.md"), encoding="utf-8").read()
BATCH_SIZE = 8
SEED = 240

# Label combination -> relative weight. "" means no responder needed.
COMBOS = {
    "police": 9, "medical": 7, "police+medical": 9, "fire": 5, "fire+medical": 4,
    "social_services": 6, "police+social_services": 6, "social_services+medical": 5,
    "police+social_services+medical": 5, "police+fire+medical": 3, "police+fire": 2,
    "traffic": 3, "medical+traffic": 4, "police+traffic": 4, "police+medical+traffic": 3,
    "fire+traffic": 2, "fire+medical+traffic": 2,
    "general_update+police": 2, "general_update+medical": 2, "general_update+police+medical": 2,
    "general_update+fire": 1, "general_update": 1,
    "": 3,
}

VARIETY = {
    "caller": ["the victim", "a witness passing by", "a family member", "a neighbor", "a child (8 to 13 years old)",
               "an elderly person", "a store or office employee", "a security guard", "a teacher or school staff member",
               "a nurse or caregiver", "a police officer or deputy on the radio", "a second caller about the same incident",
               "someone who speaks limited English", "a person who is drunk or high", "the person in crisis themselves"],
    "setting": ["a house", "an apartment building", "a highway or interstate", "a city street", "a parking lot",
                "a store or restaurant", "a school", "a workplace", "a park or trail", "a rural property or farm",
                "a motel", "a bar or club", "a bus stop or train station", "a church", "a car the caller is in"],
    "length": ["short (6 to 10 lines)", "medium (12 to 20 lines)", "long (24 to 36 lines)"],
    "style": ["calm and clear", "panicked, talking over the dispatcher", "whispering or hiding",
              "confused, gives details out of order", "angry", "crying", "keeps getting cut off",
              "very matter-of-fact", "situation changes partway through the call",
              "dispatcher gives first-aid or CPR instructions", "caller is unsure of the address",
              "includes a refused or unneeded responder (that label must stay off)"],
}

SYSTEM = f"""You write realistic, varied practice 911 call transcripts for training a text classifier.
The classifier tags each call with every responder group that needs to act on it.
These are the labeling rules the human labelers use; every call you write must be labeled
correctly under them:

<labeling_guide>
{GUIDE}
</labeling_guide>

How to write the calls:
- Write the whole call as dialogue, one turn per line, each line starting with "Dispatcher:" or "Caller:".
  Sound like real, unscripted speech: fillers, interruptions, repeated questions, addresses and
  cross streets, the dispatcher asking for details and saying who is being sent.
- Use made-up names, addresses and phone numbers. Don't copy any real, well-known 911 call.
- Each call must clearly need EXACTLY the labels you are given, under the rules above: every
  given label must be justified by what happens in the call, and no other label may apply.
- Don't name the labels or the guide's wording in the call ("social services", "general update").
  Show the situation instead, the way a real caller would describe it.
- Make the calls in one batch different from each other: different incidents, people, places and
  wording. Avoid stock phrases repeated across calls.
"""


def combo_labels(combo):
    return [l for l in combo.split("+") if l]


def describe(combo):
    labels = combo_labels(combo)
    if not labels:
        return ("NO labels: nothing to send (a wrong number, prank, hang-up, silent or butt-dial call, "
                "or a non-emergency question that the dispatcher redirects)")
    off = [l for l in LABELS if l not in labels]
    return f"exactly these labels: {', '.join(labels)} (and NOT: {', '.join(off)})"


def build_plan(n_calls, seed=SEED):
    """List of batches: {batch_id, combo, specs}. Deterministic for a given n and seed."""
    rng = random.Random(seed)
    total_w = sum(COMBOS.values())
    plan = []
    for combo, w in COMBOS.items():
        n_batches = max(1, round(n_calls * w / total_w / BATCH_SIZE))
        for b in range(n_batches):
            specs = [{k: rng.choice(v) for k, v in VARIETY.items()} for _ in range(BATCH_SIZE)]
            plan.append({"batch_id": f"{combo or 'none'}#{b:03d}", "combo": combo, "specs": specs})
    rng.shuffle(plan)
    return plan


def batch_prompt(batch):
    specs = "\n".join(f"{i + 1}. caller: {s['caller']}; place: {s['setting']}; length: {s['length']}; style: {s['style']}"
                      for i, s in enumerate(batch["specs"]))
    return f"""Write {len(batch['specs'])} different 911 calls. Every one of them needs {describe(batch['combo'])}.

Use these specs, one per call (adapt a spec if it can't fit the labels, but keep the labels exact):
{specs}

Return only a JSON array inside <calls></calls> tags, one object per call:
<calls>[{{"summary": "one sentence on what happens and why these labels apply", "transcript": "Dispatcher: ...\\nCaller: ..."}}]</calls>"""


def parse_calls(text):
    m = re.search(r"<calls>(.*?)</calls>", text, re.S)
    raw = m.group(1) if m else text[text.find("["): text.rfind("]") + 1]
    calls = json.loads(raw)
    good = []
    for c in calls:
        t = str(c.get("transcript", "")).strip()
        lines = [l for l in t.splitlines() if l.strip()]
        if len(lines) >= 4 and any(l.startswith("Dispatcher:") for l in lines) and any(l.startswith("Caller:") for l in lines):
            good.append({"summary": str(c.get("summary", "")).strip(), "transcript": "\n".join(lines)})
    return good


def call_claude(client, model, batch):
    resp = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if the model declines (violent content), the API retries on a fallback model
        output_config={"effort": "low"},
        system=[{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": batch_prompt(batch)}],
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"declined ({getattr(resp.stop_details, 'category', None)})")
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("hit max_tokens")
    text = "".join(b.text for b in resp.content if b.type == "text")
    served_by = getattr(resp, "model", model)
    return parse_calls(text), served_by


def done_batches(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as f:
        return {r["template"] for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_csv")
    ap.add_argument("--n", type=int, default=CFG["ai_calls"]["n_calls"], help="about how many calls to write")
    ap.add_argument("--model", default=CFG["ai_calls"]["model"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and one prompt, call nothing")
    a = ap.parse_args()

    plan = build_plan(a.n)
    todo = [b for b in plan if b["batch_id"] not in done_batches(a.out_csv)]
    print(f"Plan: {len(plan)} batches x {BATCH_SIZE} = {len(plan) * BATCH_SIZE} calls; {len(todo)} batches left to write.")
    if a.dry_run:
        counts = {}
        for b in plan:
            counts[b["combo"] or "(none)"] = counts.get(b["combo"] or "(none)", 0) + BATCH_SIZE
        for c, n in sorted(counts.items(), key=lambda x: -x[1]):
            print(f"  {n:4d}  {c}")
        print("\n--- example prompt ---\n" + batch_prompt(todo[0] if todo else plan[0]))
        return
    if not todo:
        return

    import anthropic
    client = anthropic.Anthropic(max_retries=4)
    fields = ["id", "template", "text"] + LABELS + ["combo", "summary", "model"]
    new_file = not os.path.exists(a.out_csv)
    lock = threading.Lock()
    failed, written = [], 0
    with open(a.out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new_file:
            w.writeheader()
        with ThreadPoolExecutor(a.workers) as pool:
            futures = {pool.submit(call_claude, client, a.model, b): b for b in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                b = futures[fut]
                try:
                    calls, served_by = fut.result()
                except Exception as e:  # keep going; a re-run retries this batch
                    failed.append(b["batch_id"])
                    print(f"[{i}/{len(todo)}] {b['batch_id']}: FAILED {type(e).__name__}: {e}", file=sys.stderr)
                    continue
                labels = combo_labels(b["combo"])
                with lock:
                    for j, c in enumerate(calls):
                        w.writerow({"id": f"ai-{b['batch_id']}-{j}", "template": b["batch_id"], "text": c["transcript"],
                                    **{l: int(l in labels) for l in LABELS}, "combo": b["combo"] or "(none)",
                                    "summary": c["summary"], "model": served_by})
                    f.flush()
                    written += len(calls)
                print(f"[{i}/{len(todo)}] {b['batch_id']}: {len(calls)} calls")
    print(f"Wrote {written} calls to {a.out_csv}.")
    if failed:
        print(f"{len(failed)} batches failed. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
