"""Build AI practice calls v2: longer, messier calls aimed at police vs social services.

Why v2: the v1 practice calls average 47 words, real calls average about 460,
and every v1 call ends with the dispatcher naming the responder ("Paramedics
are on the way"). Model v1 learned that shortcut and over-predicts social
services on police-only calls (dev precision 0.44).

How it works:
    synthetic/v2_cores/*.txt   ~140 hand-written scenario cores (written by
                               Claude in chat, not copied from real calls).
                               Each core is the part of the call that decides
                               the labels: what the caller and dispatcher say
                               about the incident. Header line:
                               "=== id | labels | note" (labels p,s,f,m,t,g or
                               "(none)"), then "C:" / "D:" lines.
    this script                wraps every core VARIANTS times in the parts
                               of a real call that carry no label signal:
                               greetings, address and cross streets read back,
                               callback number, name spelling, "stay on the
                               line", fillers, broken lines, blank caller
                               lines, cut-off endings.

The dispatcher names a responder in only some calls, at a random point and in
varied words, and never says "social services" or "crisis team". Social
services is never a dispatcher phrase, so the model has to learn it from what
the caller says.

Usage:
    python synthetic/make_ai_calls_v2.py [OUT_CSV] [--variants 3] [--seed 7]

Writes the same columns as ai_calls_v1.csv:
    id, template, text, police, social_services, fire, medical, traffic,
    general_update, combo, summary, model
`template` is the core id, so grouped cross-validation keeps variants of one
core together.
"""
import argparse
import glob
import os
import random
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]
KEY = {"p": "police", "s": "social_services", "f": "fire", "m": "medical", "t": "traffic", "g": "general_update"}

MALE = ["Marcus", "David", "Luis", "Kevin", "Tyrone", "James", "Hector", "Brian", "Andre", "Tommy",
        "Daniel", "Ray", "Jamal", "Eddie", "Sam", "Victor", "Chris", "Malik", "Pete", "Jorge"]
FEMALE = ["Tasha", "Maria", "Jennifer", "Keisha", "Linda", "Rosa", "Amanda", "Destiny", "Carol", "Mei",
          "Brittany", "Angela", "Lupe", "Sarah", "Denise", "Tiffany", "Gloria", "Nicole", "Priya", "Ruth"]
LAST = ["Johnson", "Ramirez", "Nguyen", "Washington", "Kowalski", "Okafor", "Delgado", "Brooks", "Fischer",
        "Patel", "Henderson", "Gutierrez", "O'Neill", "Mbeki", "Thibodeaux", "Larsen", "Castillo", "Moore",
        "Yamamoto", "Abernathy", "Szymanski", "Reyes", "Coleman", "Haddad"]
STREETS = ["Maple", "Oak", "Cedar", "Lincoln", "Washington", "Elm", "Birch", "Grand", "Highland", "Park",
           "Jefferson", "Pine", "Lakeview", "Mill", "Church", "Spring", "Union", "Walnut", "Franklin", "Ridge",
           "Sycamore", "Chestnut", "Harrison", "Delaware", "Kingsley", "Water", "Market", "Prospect"]
SUFFIX = ["Street", "Avenue", "Road", "Drive", "Lane", "Court", "Boulevard", "Place", "Way"]
TOWNS = ["Riverside", "Fairview", "Brookhaven", "Springfield", "Oak Park", "Milford", "Clayton", "Westbury",
         "Northgate", "Lakewood", "Glen Ellen", "Harper"]

GREET = ["911, what's the address of your emergency?", "911, what's your emergency?", "9-1-1, what is the address of the emergency?",
         "911, what's the location of your emergency?", "911. What's going on?", "Emergency, what's your location?",
         "911, what is your emergency?", "9-1-1, what's the address?"]
ACK = ["Okay.", "Okay.", "Okay.", "Alright.", "Uh-huh.", "Mm-hm.", "Got it.", "Okay, okay.", "All right.", "I understand.", "Okay, I hear you."]
FILL = ["Um, ", "Uh, ", "Yeah, ", "Like, ", "So, ", "Okay, ", "I, I ", "Um, uh, ", "Well, ", "I mean, "]
D_KEEP = ["Stay on the line with me, okay?", "Are you still there?", "I'm still here with you.",
          "Hold on one second for me.", "Okay, I'm typing this in, keep going.", "Can you hear me okay?",
          "I need you to stay calm for me, okay?", "Stay on the phone with me.", "Okay, bear with me.",
          "I'm still here. Keep talking to me.", "Hang on, I'm updating this.", "Ma'am? Are you there?",
          "Sir? Sir, can you hear me?", "Okay, take a breath for me."]
C_KEEP = ["Okay.", "Yeah.", "Yes.", "Okay, okay.", "I'm here.", "Yeah, I'm here.", "Uh-huh.", "Hello?",
          "Sorry, what?", "Can you hear me?", "Okay. Sorry.", "Yeah, yeah."]
SAY_AGAIN = ["Say that again?", "Sorry, I didn't catch that.", "Can you repeat that?", "What was that?",
             "You're breaking up, say that again.", "I'm sorry?"]
ENDS = [
    [("D", "Okay, I'm going to let you go now. If anything changes, call us right back."), ("C", "Okay. Thank you.")],
    [("D", "They should be pulling up. Do you see them?"), ("C", "Yeah, I see lights. Okay.")],
    [("D", "Stay on the line with me until they get there."), ("C", "Okay.")],
    [("C", "Hello? Hello?"), ("D", "")],
    [("D", "I'm going to stay on the line with you, okay?"), ("C", "")],
    [("C", "Okay, thank you, thank you."), ("D", "You're welcome. Call back if anything changes.")],
    [("D", "Is there anything else I should know?"), ("C", "No, I think that's it.")],
]
# Responder mentions: only some calls, random point, varied words. No social-services phrase on purpose.
NAME_RESP = {
    "police": ["I've got officers headed your way.", "I have units on the way.", "Officers are en route.",
               "I'm getting a car out to you.", "I've got police coming."],
    "medical": ["I've got the ambulance coming.", "Paramedics are on the way.", "Medics are en route.",
                "I have EMS on the way to you."],
    "fire": ["The fire department is on the way.", "I have the fire engine coming."],
    "traffic": [],
    "social_services": [],
    "general_update": [],
}
VAGUE = ["I've got help on the way.", "Somebody's going to be out there soon.", "I'm getting someone out to you.",
         "Help is on the way, okay?", "We're going to get someone over there."]


def parse_cores():
    cores = []
    for path in sorted(glob.glob(os.path.join(HERE, "v2_cores", "*.txt"))):
        cur = None
        for raw in open(path, encoding="utf-8"):
            line = raw.rstrip("\n")
            if line.startswith("==="):
                cid, labs, note = [x.strip() for x in line[3:].split("|", 2)]
                y = {l: 0 for l in LABELS}
                if labs != "(none)":
                    for k in labs.split(","):
                        y[KEY[k.strip()]] = 1
                cur = {"id": cid, "y": y, "note": note, "lines": []}
                cores.append(cur)
            elif cur is not None and re.match(r"^[CD]:", line):
                cur["lines"].append((line[0], line[2:].strip()))
    return cores


class Call:
    def __init__(self, rng):
        self.r = rng
        self.caller_m = rng.random() < 0.5
        self.first = rng.choice(MALE if self.caller_m else FEMALE)
        self.last = rng.choice(LAST)
        self.num = rng.choice([rng.randint(10, 99), rng.randint(100, 999), rng.randint(1000, 9999)])
        self.street = f"{rng.choice(STREETS)} {rng.choice(SUFFIX)}"
        self.cross = f"{rng.choice(STREETS)}"
        self.town = rng.choice(TOWNS)
        self.phone = f"555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        self.apt = rng.choice([None, None, f"{rng.randint(1, 4)}{rng.choice('ABCD')}", str(rng.randint(101, 412))])
        self.sir = "sir" if self.caller_m else "ma'am"

    def messy(self, text):
        r = self.r
        if not text:
            return text
        if r.random() < 0.25:
            text = r.choice(FILL) + text[0].lower() + text[1:]
        if r.random() < 0.06:
            words = text.split()
            if len(words) > 6:
                i = r.randint(2, len(words) - 2)
                text = " ".join(words[:i]) + " [inaudible] " + " ".join(words[i + 1:])
        if r.random() < 0.05:
            words = text.split()
            if len(words) > 5:
                text = " ".join(words[: r.randint(3, len(words) - 1)]) + "-"
        return text

    def address_block(self):
        r = self.r
        out = []
        num_words = " ".join(str(self.num))
        out.append(("D", r.choice(["What's the address there?", "Okay, what's the address?", "Where are you located?",
                                    "What's the address of where this is happening?", "Okay. What's your address?"])))
        if r.random() < 0.35:
            out.append(("C", r.choice(["Um, hold on, I'm not sure of the number.", "It's, uh, hold on.",
                                       "I don't know the exact address."])))
            out.append(("D", r.choice(["Do you know what street you're on?", "What's the closest cross street?",
                                       "Okay, look for a house number or a sign."])))
        out.append(("C", r.choice([f"{self.num} {self.street}.", f"It's {num_words}, {self.street}.",
                                   f"{self.street}, {self.num}.", f"I'm at {self.num} {self.street} in {self.town}."])))
        if r.random() < 0.6:
            out += r.choice([[("D", f"{self.num} {self.street}?"), ("C", r.choice(["Yes.", "Yeah.", "Yeah, that's right."]))],
                             [("D", f"Did you say {self.num + 10}?"), ("C", f"No, {self.num}, {num_words}.")],
                             [("D", "In what city?"), ("C", f"{self.town}.")],
                             [("D", f"{self.num} {self.street.split()[0]}?"), ("C", f"Yes, in {self.town}.")]])
        if self.apt and r.random() < 0.8:
            out.append(("D", "Is that a house or an apartment?"))
            out.append(("C", r.choice([f"Apartment {self.apt}.", f"It's an apartment, {self.apt}.",
                                       f"Unit {self.apt}, second floor."])))
        if r.random() < 0.5:
            out.append(("D", "What's the closest cross street?"))
            out.append(("C", r.choice([f"{self.cross}.", f"Um, {self.cross}, I think.", f"It's right by {self.cross}.",
                                       f"Between {self.cross} and, uh, I don't know the other one."])))
        return out

    def phone_block(self):
        r = self.r
        out = [("D", r.choice(["What's the number you're calling from?", "What's a good callback number for you?",
                               "In case we get disconnected, what's your phone number?"]))]
        if r.random() < 0.15:
            out.append(("C", ""))
            out.append(("D", r.choice(SAY_AGAIN)))
        out.append(("C", r.choice([f"{self.phone}.", f"It's {self.phone}.", f"Uh, {self.phone}, that's my cell."])))
        if r.random() < 0.4:
            out.append(("D", f"{self.phone}?"))
            out.append(("C", r.choice(["Yes.", "Yeah.", "Mm-hm."])))
        return out

    def name_block(self):
        r = self.r
        out = [("D", r.choice(["What's your name?", "And what's your name?", "Can I get your name?",
                               "Okay, what's your first and last name?"]))]
        out.append(("C", r.choice([f"{self.first} {self.last}.", f"{self.first}.", f"It's {self.first} {self.last}.",
                                   f"My name's {self.first}."])))
        if r.random() < 0.35:
            out.append(("D", "Can you spell your last name for me?"))
            out.append(("C", "-".join(self.last.upper().replace("'", ""))))
        return out


# Label-neutral exchanges real dispatchers use on almost every kind of call.
NEUTRAL = [
    [("D", "What does the outside of the building look like?"), ("C", "{house}")],
    [("D", "Is the front door unlocked?"), ("C", "{yesno}")],
    [("D", "Are there any dogs at the address?"), ("C", "{dogs}")],
    [("D", "Are there any weapons in the home?"), ("C", "No. Not that I know of.")],
    [("D", "What are you wearing, so they know who you are when they get there?"), ("C", "{wear}")],
    [("D", "Can you turn the porch light on for me?"), ("C", "Okay. Hold on. Okay, it's on.")],
    [("D", "Is that a house or an apartment building?"), ("C", "{home}")],
    [("D", "Do you know if there's a gate code?"), ("C", "{gate}")],
    [("D", "Okay, what's the phone number you're calling from, just in case we get cut off?"), ("C", "Same one. The one I'm on.")],
    [("D", "How old are you?"), ("C", "{age}.")],
    [("D", "Is your phone charged? I don't want to lose you."), ("C", "{battery}")],
    [("D", "Is there any parking out front?"), ("C", "There's a driveway, or just the street.")],
    [("D", "Can you get the door unlocked for them?"), ("C", "Yeah. Okay. It's unlocked now.")],
    [("D", "I'm going to ask you a lot of questions. It doesn't slow anything down, okay?"), ("C", "Okay.")],
    [("D", "Okay, I'm putting all of this in. Give me one second."), ("C", "Okay."), ("D", "Okay, I'm back.")],
    [("C", "How long is it going to be?"), ("D", "They're coming as fast as they can. Stay with me.")],
    [("C", "Are they almost here?"), ("D", "They're on their way. I'm watching it on my screen.")],
    [("C", "Should I go outside?"), ("D", "No, stay where you are for now. I'll tell you when.")],
    [("C", "Sorry, I'm shaking."), ("D", "That's okay. You're doing fine.")],
    [("C", "Hold on, my phone's dying, let me plug it in."), ("D", "Okay."), ("C", "Okay, I'm back.")],
    [("D", "Can you see the street from where you are?"), ("C", "{yesno}")],
    [("D", "Is it a two story or one story?"), ("C", "{story}")],
    [("D", "Do you know the people there?"), ("C", "{know}")],
    [("D", "Is the TV on? I want you to turn it down so I can hear you."), ("C", "Yeah, sorry. Okay.")],
]
FILLS = {
    "house": ["White house, blue shutters.", "It's the brick one with the green door.", "Tan building, there's a big tree out front.",
              "It's the corner unit, there's a red car in the driveway.", "Gray siding, a chain-link fence."],
    "yesno": ["Yes.", "No.", "I think so.", "I'm not sure.", "Yeah."],
    "dogs": ["No dogs.", "One, but he's friendly.", "No. A cat.", "There's a dog, I'll put him in the back."],
    "wear": ["A gray hoodie and jeans.", "A blue jacket.", "Black coat, I'll wave at them.", "Pajamas, a pink robe."],
    "home": ["House.", "Apartment building, three floors.", "It's a duplex.", "Townhouse."],
    "gate": ["No gate.", "It's star one two three four, I think.", "There's no code, it's always open."],
    "age": ["Thirty-four", "Fifty-two", "Twenty-six", "Sixty-one", "Forty", "Nineteen", "Seventy"],
    "battery": ["Like twenty percent.", "Yeah, it's fine.", "It's low, I'll plug it in."],
    "story": ["Two story.", "Just one.", "One story with a basement."],
    "know": ["Kind of.", "No.", "A little, just to say hi.", "Yes."],
}


def fill(t, r):
    return re.sub(r"\{(\w+)\}", lambda m: r.choice(FILLS[m.group(1)]) if m.group(1) in FILLS else m.group(0), t)


def build(core, rng, variant):
    r = rng
    c = Call(rng)
    names = {"{m}": rng.choice(MALE), "{f}": rng.choice(FEMALE)}
    core_lines = [(s, t.replace("{m}", names["{m}"]).replace("{f}", names["{f}"])) for s, t in core["lines"]]
    # Split the core into turns that end right before a dispatcher line, so nothing
    # gets inserted between a question and its answer.
    turns, cur = [], []
    for i, ln in enumerate(core_lines):
        cur.append(ln)
        nxt = core_lines[i + 1][0] if i + 1 < len(core_lines) else "D"
        if ln[0] == "C" and nxt == "D":
            turns.append(cur)
            cur = []
    if cur:
        turns.append(cur)

    out = [("D", r.choice(GREET))]
    if r.random() < 0.15:
        out += [("C", r.choice(["Hello?", "Hi, um, hello?", "Yes, hello, can you hear me?"])),
                ("D", r.choice(["Yes, this is 911. What's going on?", "I can hear you. What's your emergency?"]))]
    addr_first = r.random() < 0.45
    if addr_first:
        out.append(("C", f"{c.num} {c.street}." if r.random() < 0.5 else
                    r.choice(["Hi, yes, I need someone at", "Yeah, I'm at", "I need help at"]) + f" {c.num} {c.street}."))
        if r.random() < 0.6:
            out += r.choice([[("D", f"{c.num} {c.street}?"), ("C", r.choice(["Yes.", "Yeah, that's right."]))],
                             [("D", "In what city?"), ("C", f"{c.town}.")],
                             [("D", f"Did you say {c.num}?"), ("C", r.choice(["Yes.", f"Yes, {c.num}."]))]])
        out.append(("D", r.choice(["Okay, tell me exactly what happened.", "What's going on there?",
                                   "Okay. What's happening?", "Tell me what's going on."])))

    # Pieces to slot in between core turns.
    slots = []
    if not addr_first:
        slots.append(c.address_block())
    blocks = [c.phone_block(), c.name_block()]
    slots += blocks if r.random() < 0.8 else blocks[:1]
    for ex in r.sample(NEUTRAL, r.randint(6, 11)):
        slots.append([(s, fill(t, r)) for s, t in ex])
    for _ in range(r.randint(2, 5)):
        slots.append([("D", r.choice(D_KEEP)), ("C", r.choice(C_KEEP))])
    if r.random() < 0.3:
        slots.append([("C", r.choice(["Wait, what?", "Hold on.", "Sorry, my kid's talking to me."])),
                      ("D", r.choice(SAY_AGAIN + ["Take your time."]))])
    # Responder mention: about 40% of calls, varied words, never a social-services phrase.
    y = core["y"]
    mention = None
    if r.random() < 0.4:
        named = [l for l in LABELS if y[l] and NAME_RESP[l]]
        mention = r.choice(NAME_RESP[r.choice(named)]) if named else (r.choice(VAGUE) if any(y.values()) else None)
    elif r.random() < 0.2 and any(y.values()):
        mention = r.choice(VAGUE)
    if mention:
        slots.append([("D", mention)] + ([("C", r.choice(["Okay.", "Thank you.", "Please hurry."]))] if r.random() < 0.6 else []))
    first = slots[0] if not addr_first else None
    rest_slots = slots[1:] if first else slots
    r.shuffle(rest_slots)

    # First 1-2 turns of the story, then (if not given yet) the address, then the rest interleaved.
    k = min(len(turns), r.choice([1, 1, 2]))
    for t in turns[:k]:
        out += t
    if first:
        out += first
    remaining = turns[k:]
    gaps = len(remaining) + 1
    per_gap = [[] for _ in range(gaps)]
    for sl in rest_slots:
        per_gap[r.randrange(gaps)].append(sl)
    for gi in range(gaps):
        for sl in per_gap[gi]:
            out += sl
        if gi < len(remaining):
            t = list(remaining[gi])
            if r.random() < 0.2 and t[-1][0] == "C":
                t.append(("D", r.choice(ACK)))
            out += t

    if r.random() < 0.4:
        out += [("D", r.choice(["Okay, and you said the address was what again?", f"Just to confirm, you're at {c.num} {c.street}?",
                                f"Let me read that back to you. {c.num} {c.street}, correct?"])),
                ("C", r.choice(["Yes.", "Yeah, that's it.", f"Yes, {c.num}.", "Right."]))]
    ending = r.random()
    if ending < 0.6:
        out += r.choice(ENDS)
    elif ending < 0.8 and len(out) > 4:
        s, t = out[-1]
        out[-1] = (s, " ".join(t.split()[: max(1, len(t.split()) // 2)]))  # call cut off mid-sentence

    lines = []
    for s, t in out:
        who = "Dispatcher" if s == "D" else "Caller"
        if s == "C":
            t = c.messy(t)
            if t and r.random() < 0.07 and ". " in t:
                a, b = t.split(". ", 1)
                lines += [f"{who}: {a}.", f"{who}: {b}"]
                continue
            if r.random() < 0.02:
                lines.append(f"{who}:")
        elif r.random() < 0.08 and t.startswith("Okay"):
            t = t.replace("Okay", f"Okay, {c.sir}", 1)
        lines.append(f"{who}: {t}" if t else f"{who}:")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_csv", nargs="?", default=os.path.join(HERE, "ai_calls_v2.csv"))
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    rows = []
    for core in parse_cores():
        for v in range(a.variants):
            y = core["y"]
            combo = "+".join(l for l in LABELS if y[l]) or "(none)"
            rows.append({"id": f"ai2-{core['id']}-{v:02d}", "template": core["id"], "text": build(core, rng, v),
                         **y, "combo": combo, "summary": core["note"],
                         "model": "claude-opus-5-5 (cores written in chat) + make_ai_calls_v2.py"})
    df = pd.DataFrame(rows)
    df.to_csv(a.out_csv, index=False)
    w = df.text.str.split().str.len()
    print(f"Wrote {len(df)} calls from {df.template.nunique()} cores to {a.out_csv}")
    print(f"Words per call: mean {w.mean():.0f}, median {w.median():.0f}, min {w.min()}, max {w.max()}")
    print(df.combo.value_counts().to_string())


if __name__ == "__main__":
    main()
