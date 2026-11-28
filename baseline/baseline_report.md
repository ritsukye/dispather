# Dispather baseline report

Data: `synthetic_transcripts.csv` (2000 transcripts)

Label counts: police 516, social_services 417, fire 435, medical 679, traffic 642, general_update 399

## A. Random 80/20 split (optimistic)

Same sentence templates appear in train and test, so this mostly measures memorisation.

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| police | 1.00 | 1.00 | 1.00 | 103.00 |
| social_services | 1.00 | 1.00 | 1.00 | 72.00 |
| fire | 1.00 | 1.00 | 1.00 | 93.00 |
| medical | 1.00 | 1.00 | 1.00 | 135.00 |
| traffic | 1.00 | 1.00 | 1.00 | 138.00 |
| general_update | 1.00 | 1.00 | 1.00 | 76.00 |
| micro avg | 1.00 | 1.00 | 1.00 | 617.00 |
| macro avg | 1.00 | 1.00 | 1.00 | 617.00 |

Exact-match accuracy 1.00, Hamming loss 0.000

## B. 5-fold cross-validation grouped by template (more honest)

Every test sentence pattern is unseen in training. This is the number to watch.

| label | precision | recall | f1-score | support |
|---|---|---|---|---|
| police | 0.59 | 0.31 | 0.41 | 516.00 |
| social_services | 0.85 | 0.70 | 0.77 | 417.00 |
| fire | 1.00 | 0.44 | 0.61 | 435.00 |
| medical | 0.52 | 0.11 | 0.18 | 679.00 |
| traffic | 0.96 | 0.55 | 0.70 | 642.00 |
| general_update | 1.00 | 0.44 | 0.61 | 399.00 |
| micro avg | 0.84 | 0.41 | 0.55 | 3088.00 |
| macro avg | 0.82 | 0.43 | 0.55 | 3088.00 |

Exact-match accuracy 0.19, Hamming loss 0.173

## C. Police vs social services confusion (grouped CV)

Rows are the true police/social combination, columns are what the model predicted.

| true \ predicted | police only | social only | both | neither |
|---|---|---|---|---|
| police only | 101 | 5 | 6 | 256 |
| social only | 42 | 170 | 18 | 39 |
| both | 21 | 71 | 33 | 23 |
| neither | 54 | 39 | 0 | 1122 |

- Social-services-only calls that the model also sent police to: 60 of 269
- Calls needing social services where the model missed social services: 125 of 417

### Example police/social mistakes (one per template)

| transcript | true | predicted |
|---|---|---|
| hi, my neighbor is yelling and acting aggressive at my apartment building, I don't feel safe can you send someone | police | (none) |
| there is a suspicious person acting strange outside Highway 101 near exit 12 looking into cars I'm at Highway 101 near exit 12 | police | (none) |
| somebody stole my car from Riverside Park about ten minutes ago I'm at Riverside Park | police | (none) |
| 911 what's your emergency? I'm a caseworker and my client at the gas station on Route 9 is in crisis and needs a mobile crisis team please hurry | social_services | police |
| yes hi, a car hit a cyclist at the corner of 5th and Oak, he's bleeding and traffic is stopped | medical, traffic | police |
| 911 what's your emergency? a drunk driver is swerving all over the library, going the wrong way can you send someone | police, traffic | traffic |
| 911 what's your emergency? a man is suicidal and barricaded in the bathroom with a weapon I'm at Elm Avenue | police, social_services | (none) |
| uh, someone is off their meds and got violent, they pushed my mom and broke the window | police, social_services | social_services |
| please hurry, an older guy is on the bridge near Riverside Park and says he's going to jump | police, social_services | (none) |
| please hurry, hit and run on the shelter on Grove St, the car took off and the lane is blocked can you send someone | police, traffic | traffic |
| yes hi, my neighbor is unhoused and asking for a shelter bed tonight near the shelter on Grove St can you send someone | social_services | (none) |
| hi, someone just broke into the house at the shelter on Grove St, I can hear them inside I'm at the shelter on Grove St | police | (none) |

## D. Top words pushing toward each label

- **police**: people, acting, people at, at people, off, following, going, into, took off, me
- **social_services**: they, in, people at, at people, need, is in, mental, worried, himself, crisis
- **fire**: fire, smoke, on fire, fire and, is on, car is, garage, and is, behind, flames
- **medical**: car, fire and, is, their, and is, hurt, ambulance, breathing, car is, having
- **traffic**: are, car, over, the road, road, all over, blocking, blocked, is blocked, car is
- **general_update**: earlier, update, update on, called, my earlier, earlier call, still, called earlier, just, call
