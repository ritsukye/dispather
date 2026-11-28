"""Generate a small synthetic, multi-label set of 911-style call transcripts.

GUESS: no real data exists in the project yet, so these are template-built
snippets. Labels follow the responder groups named in Dispather.pdf:
police, social_services, fire, medical, traffic (road closures), general_update.

The police vs social_services boundary is deliberately blurry: many scenarios
(welfare checks, someone yelling in public, a person threatening self-harm
with a weapon) share vocabulary, and some need both responders.
"""
import csv
import random
import sys

LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]

PLACES = ["Main St", "the corner of 5th and Oak", "Riverside Park", "the bus station",
          "Elm Avenue", "the gas station on Route 9", "my apartment building",
          "the library", "Walmart parking lot", "Highway 101 near exit 12",
          "Lincoln Elementary", "the shelter on Grove St"]
WHO = ["my brother", "my neighbor", "a man", "a woman", "my son", "my daughter",
       "an older guy", "a teenager", "my roommate", "someone", "my mom", "a homeless man"]

# Each scenario: (labels, list of templates). {p}=place, {w}=person
SCENARIOS = [
    # ---- police only
    ({"police"}, [
        "someone just broke into the house at {p}, I can hear them inside",
        "{w} grabbed my purse and ran toward {p}",
        "there are shots fired near {p}, I heard like four gunshots",
        "{w} is breaking car windows at {p} and stealing stuff",
        "my ex is outside {p} and violating the restraining order, he won't leave",
        "I want to report a robbery at {p}, the guy had a gun",
        "two guys are fighting at {p} and one pulled a knife on the other",
        "somebody stole my car from {p} about ten minutes ago",
        "{w} is threatening to hurt me and is banging on my door",
        "there is a burglary in progress at {p}, the alarm is going off",
        "someone is trying to kick in my back door right now",
        "{w} assaulted the cashier at {p} and took off on foot",
        "a guy with a gun is waving it around at {p}",
        "{w} is being attacked by a group of people outside {p}",
        "there's a man in a ski mask trying door handles at {p}",
        "my husband hit me and he's still in the house",
        "somebody vandalized my car and slashed the tires at {p}",
        "I think someone is stalking me, the same car keeps following me to {p}",
    ]),
    # ---- social services only
    ({"social_services"}, [
        "{w} is having a mental health crisis and isn't making sense, they're not dangerous just really confused",
        "I'm worried about {w}, they've been crying for hours and saying they feel hopeless",
        "{w} is homeless and sleeping outside {p} in the cold, can someone check on them",
        "{w} has schizophrenia and stopped taking their medication, they're scared and hearing voices",
        "I need help, {w} is having a panic attack and keeps saying they can't cope anymore",
        "can someone do a welfare check on {w}, they've been really depressed and won't answer the phone",
        "{w} is wandering around {p} talking to himself, seems confused but calm",
        "{w} has dementia and got lost near {p}, they're calm but don't know where they are",
        "I'm calling because {w} is going through a really bad episode and needs a counselor",
        "{w} is a teenager who ran away and is staying at {p}, they need somewhere safe",
        "{w} keeps saying nobody would miss them and they don't want to be here anymore",
        "{w} is anxious and overwhelmed, they asked me to call someone to talk to",
        "{w} is unhoused and asking for a shelter bed tonight near {p}",
        "{w} has autism and is having a meltdown at {p}, they're overstimulated but not hurting anyone",
        "{w} is grieving and hasn't eaten in days, I'm worried about their mental state",
        "{w} is paranoid and thinks people are watching them, they're frightened",
        "I'm a caseworker and my client at {p} is in crisis and needs a mobile crisis team",
        "{w} is intoxicated and disoriented outside {p} but peaceful, needs a ride to detox",
    ]),
    # ---- police + social services (the hard overlap)
    ({"police", "social_services"}, [
        "{w} is in a mental health crisis and has a knife, threatening to hurt himself at {p}",
        "{w} is screaming and throwing things at people at {p}, I think they're having an episode",
        "{w} is threatening to kill himself and says he has a gun in the house",
        "{w} is off their meds and got violent, they pushed my mom and broke the window",
        "{w} is on the bridge near {p} and says he's going to jump",
        "{w} is yelling at people at {p} and blocking the entrance, seems like a mental health thing",
        "{w} is hallucinating and swinging a bat at people at {p}",
        "{w} is suicidal and barricaded in the bathroom with a weapon",
        "{w} is in psychosis and tried to choke someone at {p}",
    ]),
    # ---- ambiguous wording, labeled police (to stress the boundary)
    ({"police"}, [
        "{w} is yelling and acting aggressive at {p}, I don't feel safe",
        "{w} is acting erratic and following people around {p}",
        "there is a suspicious person acting strange outside {p} looking into cars",
    ]),
    # ---- ambiguous wording, labeled social services
    ({"social_services"}, [
        "{w} is yelling at nobody at {p}, they seem upset but aren't bothering anyone",
        "{w} is acting strange and crying outside {p}, I think they need help",
        "{w} has been sitting at {p} all day talking to themselves, I'm worried",
    ]),
    # ---- fire
    ({"fire"}, [
        "there's smoke coming out of the building at {p}",
        "my kitchen is on fire, the stove caught fire and it's spreading",
        "I smell gas really strong in {p}",
        "there's a brush fire near {p}, the flames are getting bigger",
        "the smoke alarm is going off and I can see flames from the garage",
        "a dumpster is on fire behind {p}",
        "I see a wildfire on the hill behind {p}, there's a lot of smoke",
        "an electrical outlet sparked and the wall is burning",
        "there's a car fire in the parking garage at {p}",
        "the carbon monoxide detector is beeping and we feel dizzy",
        "a transformer exploded near {p} and the wires are sparking",
        "the apartment next door is filling with smoke, I think something is burning",
    ]),
    # ---- medical
    ({"medical"}, [
        "{w} collapsed and isn't breathing, please send an ambulance",
        "{w} is having chest pain and can't catch their breath",
        "{w} fell down the stairs and I think their leg is broken",
        "{w} is having a seizure at {p}",
        "{w} is diabetic and passed out, they're not responding",
        "{w} took too many pills, I think it's an overdose, they're barely conscious",
        "my wife is pregnant and her water broke, the baby is coming",
        "{w} is bleeding a lot from a cut on their arm",
        "{w} is having an allergic reaction, their throat is swelling up",
        "{w} is unconscious on the floor and I can't wake them",
        "{w} might be having a stroke, their face is drooping and speech is slurred",
        "{w} hit their head and is throwing up and dizzy",
        "{w} is choking on food and turning blue",
        "an elderly man fainted at {p} and has a weak pulse",
    ]),
    # ---- fire + medical
    ({"fire", "medical"}, [
        "the house at {p} is on fire and {w} has burns and is coughing",
        "{w} inhaled a lot of smoke from the fire and is struggling to breathe",
    ]),
    # ---- traffic
    ({"traffic"}, [
        "there's a tree down blocking both lanes on {p}",
        "the traffic lights are out at {p} and cars are backed up",
        "there's a big pothole and debris all over {p}, cars are swerving",
        "a stalled truck is blocking the road at {p}",
        "the road is flooded at {p}, cars can't get through",
        "power lines are down across {p}, the street is blocked",
        "there's a sinkhole in the middle of {p}",
        "a semi jackknifed on {p} and lanes are closed",
        "construction cones are knocked over and blocking {p}",
        "there's ice all over {p} and cars are sliding off the road",
    ]),
    # ---- traffic + medical (+ police) collisions
    ({"traffic", "medical"}, [
        "there was a car accident on {p}, someone is hurt and the road is blocked",
        "a car hit a cyclist at {p}, he's bleeding and traffic is stopped",
    ]),
    ({"traffic", "medical", "fire"}, [
        "two car crash on {p}, one car is smoking and the driver is trapped and injured",
        "multi vehicle collision on {p}, a car is on fire and people are hurt",
    ]),
    ({"traffic", "police"}, [
        "a drunk driver is swerving all over {p}, going the wrong way",
        "hit and run on {p}, the car took off and the lane is blocked",
    ]),
    # ---- general updates (follow-ups / informational)
    ({"general_update"}, [
        "I called earlier about {p}, just wanted to update that it's all clear now",
        "this is a follow up, the person I called about at {p} left the area",
        "I'm calling back to cancel my earlier call, it was a false alarm",
        "just letting you know the officers already arrived at {p}, thank you",
        "update on my earlier call, the power is back on at {p}",
        "is there any update on the road closure near {p}",
    ]),
    ({"general_update", "medical"}, [
        "update on my earlier call, {w} is breathing again but still needs the ambulance",
    ]),
    ({"general_update", "traffic"}, [
        "I called earlier, the accident on {p} is cleared but there's still glass all over the road",
    ]),
]

FILLERS_PRE = ["", "hi, ", "hello yes, ", "uh, ", "please hurry, ", "um I'm not sure who to call but ",
               "911 what's your emergency? ", "yes hi, "]
FILLERS_POST = ["", " please hurry", " I don't know what to do", " can you send someone",
                " I'm at {p}", " thank you", " it's been about twenty minutes"]


def make(n, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        si = rng.randrange(len(SCENARIOS))
        labels, templates = SCENARIOS[si]
        ti = rng.randrange(len(templates))
        t = templates[ti]
        text = (rng.choice(FILLERS_PRE) + t + rng.choice(FILLERS_POST)).format(
            p=rng.choice(PLACES), w=rng.choice(WHO))
        rows.append({"id": f"syn{i:05d}", "template": f"s{si}t{ti}", "text": text,
                     **{l: int(l in labels) for l in LABELS}})
    return rows


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic_transcripts.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    rows = make(n, seed=7)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "template", "text", *LABELS])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")
