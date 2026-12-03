# Stacked adopted changes vs baseline

Synthetic grouped 5-fold CV, 3 seeds, held-out calls in real-call form. mean (sd over seeds). Δ = paired difference vs baseline. No real calls used.

| axis | variant | micro F1 | macro F1 | exact | Hamming | cost/call | labels/call | empty | Δmicro | Δmacro | Δcost | adopt |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| — | baseline | 0.590 (0.005) | 0.318 (0.002) | 0.299 | 0.202 | 3.572 (0.025) | 1.26 | 0.153 | +0.000 | +0.000 | +0.000 | baseline |
| combined | stack: word+char + chunks max + LR C=10.0 + NB-SVM (NB-weighted LR) + max-F1 (inner) + Platt + Bayes cutoff | 0.798 (0.015) | 0.775 (0.018) | 0.462 | 0.117 | 1.264 (0.090) | 1.78 | 0.050 | +0.208 | +0.457 | -2.308 | True |

## Per-label F1 and errors (mean false negatives / false positives over seeds, 2421 calls)

| variant | police | social_services | fire | medical | traffic | general_update |
|---|---|---|---|---|---|---|
| baseline | 0.81 (95/443) | 0.73 (35/502) | 0.00 (429/0) | 0.37 (849/0) | 0.00 (382/0) | 0.00 (194/0) |
| stack: word+char + chunks max + LR C=10.0 + NB-SVM (NB-weighted LR) + max-F1 (inner) + Platt + Bayes cutoff | 0.80 (129/437) | 0.76 (202/148) | 0.73 (127/96) | 0.88 (62/235) | 0.71 (148/47) | 0.79 (66/2) |
