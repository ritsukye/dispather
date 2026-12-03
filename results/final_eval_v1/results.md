# Final evaluation (scikit-learn 1.9.1)

v0 = TF-IDF + one-vs-rest logistic regression (baseline/train_baseline.py), threshold 0.5, trained only on the 2,000 template synthetic calls. No retraining or tuning on real calls.

## Summary (v0)

| setting | n | exact_match | hamming_loss | micro_f1 | macro_f1 | macro_f1_present |
|---|---|---|---|---|---|---|
| synthetic random split (80/20) | 400 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 |
| synthetic grouped split (5-fold by template) | 2000 | 0.193 | 0.173 | 0.546 | 0.548 | 0.548 |
| real calls 0-49 (consensus) | 50 | 0.140 | 0.280 | 0.288 | 0.220 | 0.264 |
| real calls 0-517 (all) | 518 | 0.093 | 0.289 | 0.246 | 0.212 | 0.212 |
| real calls 50-517 (AI-assisted, reviewed) | 468 | 0.088 | 0.290 | 0.242 | 0.210 | 0.210 |

## Per category: synthetic random split (80/20)

| label | precision | recall | f1 | support | predicted_positive |
|---|---|---|---|---|---|
| police | 1.000 | 1.000 | 1.000 | 103 | 103 |
| social_services | 1.000 | 1.000 | 1.000 | 72 | 72 |
| fire | 1.000 | 1.000 | 1.000 | 93 | 93 |
| medical | 1.000 | 1.000 | 1.000 | 135 | 135 |
| traffic | 1.000 | 1.000 | 1.000 | 138 | 138 |
| general_update | 1.000 | 1.000 | 1.000 | 76 | 76 |

## Per category: synthetic grouped split (5-fold by template)

| label | precision | recall | f1 | support | predicted_positive |
|---|---|---|---|---|---|
| police | 0.585 | 0.312 | 0.407 | 516 | 275 |
| social_services | 0.854 | 0.700 | 0.769 | 417 | 342 |
| fire | 1.000 | 0.444 | 0.615 | 435 | 193 |
| medical | 0.525 | 0.109 | 0.180 | 679 | 141 |
| traffic | 0.960 | 0.555 | 0.703 | 642 | 371 |
| general_update | 1.000 | 0.444 | 0.615 | 399 | 177 |

## Per category: real calls 0-49 (consensus)

| label | precision | recall | f1 | support | predicted_positive |
|---|---|---|---|---|---|
| police | 1.000 | 0.275 | 0.431 | 40 | 11 |
| social_services | 0.600 | 0.333 | 0.429 | 9 | 5 |
| fire | 1.000 | 0.300 | 0.462 | 10 | 3 |
| medical | 0.000 | 0.000 | 0.000 | 37 | 0 |
| traffic | 0.000 | 0.000 | 0.000 | 3 | 0 |
| general_update | 0.000 | 0.000 | 0.000 | 0 | 0 |

## Per category: real calls 0-517 (all)

| label | precision | recall | f1 | support | predicted_positive |
|---|---|---|---|---|---|
| police | 0.977 | 0.230 | 0.372 | 374 | 88 |
| social_services | 0.385 | 0.278 | 0.323 | 108 | 78 |
| fire | 0.920 | 0.253 | 0.397 | 91 | 25 |
| medical | 1.000 | 0.011 | 0.022 | 361 | 4 |
| traffic | 0.800 | 0.087 | 0.157 | 46 | 5 |
| general_update | 0.000 | 0.000 | 0.000 | 12 | 1 |

## Per category: real calls 50-517 (AI-assisted, reviewed)

| label | precision | recall | f1 | support | predicted_positive |
|---|---|---|---|---|---|
| police | 0.974 | 0.225 | 0.365 | 334 | 77 |
| social_services | 0.370 | 0.273 | 0.314 | 99 | 73 |
| fire | 0.909 | 0.247 | 0.388 | 81 | 22 |
| medical | 1.000 | 0.012 | 0.024 | 324 | 4 |
| traffic | 0.800 | 0.093 | 0.167 | 43 | 5 |
| general_update | 0.000 | 0.000 | 0.000 | 12 | 1 |

