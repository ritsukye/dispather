# Dispather labeling guide (v1, locked)

You'll use this guide to hand-label the 518 real calls in
`spikecodes/911-call-transcripts`. Those labels become the **test set**, so
both labelers need to follow the same rules every time.

## The question you're answering

> **Which responder groups would need to know about or act on this call?**

- **Pick every label that applies.** Most calls get 1 or 2 (multi-label).
- **Label the whole call, not just the opening line.** If a break-in turns
  into a shooting halfway through, the call is police **and** medical.
- **Count needs the call shows, not guesses.** Label medical if someone is
  hurt, an ambulance is asked for, or the dispatcher sends one. Don't label
  medical just because someone *could* get hurt.
- **If the caller turns down a responder** ("no, I don't need an ambulance")
  and nothing changes later, leave that label off.
- **"None" is allowed** (`n`): hang-ups, wrong numbers, pranks, calls with
  nothing to send.

## The six labels

| Key | Label | Use it when | Short example |
|---|---|---|---|
| `p` | **police** | Crime, threat, weapon, violence, break-in, suspect, fight, missing person, or someone in danger from another person | "Someone broke into my car and they have a gun" |
| `s` | **social_services** | Mental-health crisis, suicidal talk, overdose or substance follow-up, homelessness, welfare check on a vulnerable person, child or elder neglect, domestic situation that needs support beyond an arrest | "My brother says he wants to end it all" |
| `f` | **fire** | Fire, smoke, gas leak, explosion, hazardous materials, someone trapped (rescue), downed power lines | "There's smoke coming out of my neighbor's kitchen" |
| `m` | **medical** | Injury, illness, unconscious, not breathing, overdose, shot or stabbed, ambulance asked for or sent | "He's bleeding a lot, please hurry" |
| `t` | **traffic** | Crash, road blocked, hit-and-run, reckless or drunk driver, hazard on the road, road closure | "Two cars collided and the lane is blocked" |
| `g` | **general_update** | The caller is updating an incident that's already reported ("I called earlier..."), or gives info that changes an active response. **This is its own label.** | "Update on my earlier call, he's breathing again" |

## Rules for tricky cases

| Situation | Labels |
|---|---|
| Overdose | **medical + social_services** (social services follows up) |
| Suicidal person, no injury yet | social_services (add police if there's a weapon or a threat to others) |
| Suicide attempt with injury | medical + social_services |
| Domestic violence happening now | police (add social_services if the caller asks for support or kids are involved; add medical if anyone is hurt) |
| Car crash with injuries | traffic + medical (add police for hit-and-run or DUI) |
| Car fire on the road | fire + traffic |
| Person acting strangely, not violent | social_services |
| Person acting strangely and threatening people | police + social_services |
| Caller calls back about the same incident | general_update plus the labels the incident still needs |

**Still unsure?** Pick your best guess and add `?`. The call gets flagged
`unsure=1`, and you and your partner talk it over later.

## Worked example (real call #1)

What happens on the call:
1. The caller reports that a group in a red Jeep threw bottles at the car
   and one of them pulled a gun. The dispatcher sends an officer.
2. The dispatcher asks if they need an ambulance. The caller says no.
3. Later, the attackers come back and shoot the caller's brother, who is
   "bleeding a lot". The dispatcher sends an ambulance.

| Label | ? | Why |
|---|---|---|
| police | **1** | Gun, assault, suspects, an officer is sent |
| social_services | 0 | No crisis or follow-up need |
| fire | 0 | Nothing for fire |
| medical | **1** | Someone gets shot later in the call (the earlier "no ambulance" no longer counts) |
| traffic | 0 | The incident is on a road, but no crash or blocked road is reported |
| general_update | 0 | First report, not an update |

What you type in the labeling notebook:

    Labels> pm / brother shot later in call, ambulance sent

The row that gets saved in `MyDrive/Fall 2026 Quarter/CSEN240 – Machine Learning/dispather/data/labels_<yourname>.csv`:

    call_id,labeler,police,social_services,fire,medical,traffic,general_update,unsure,notes,guide_version,labeled_at
    1,rits,1,0,0,1,0,0,0,"brother shot later in call, ambulance sent",v1,2026-11-29T07:10:00+00:00

## How the labels stay locked

1. **The label set above is final for this round.** The names and the
   `guide_version: v1` are in `config.yaml`, and every saved row records
   the version it was labeled under.
2. **Calibrate first.** Before splitting up the work, you and your partner
   each label the same **first 20 calls** on your own, then compare. Where
   you disagree, add a rule to the tricky-cases table *now*.
3. **After calibration, don't change definitions in the middle.** If you
   really have to change one, agree on it together, bump the version to
   `v2` in both this file and `config.yaml`, note the change below, and
   relabel the calls it affects.
4. **Check agreement.** Both of you label calls 0–49. The rest are split:
   one person does 50–283, the other does 284–517. Comparing the shared 50
   tells you how consistent your labels are.

## Change log

- v1 (2026-11-29): first locked version.
