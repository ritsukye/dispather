# Truncated SVD (LSA) experiment

Selection columns use only synthetic/AI data; real-call columns are scored after choices are fixed.

## A: v0 (template data, cutoff 0.5)

| setup | SVD k | selection score | real 0-49 micro | real 0-517 micro | real 0-517 macro | exact | medical recall |
|---|---|---|---|---|---|---|---|
| full/word/whole | none | 0.546 | 0.288 | 0.246 | 0.212 | 0.093 | 0.01 |
| full/word/whole | 50 | 0.604 | 0.366 | 0.345 | 0.283 | 0.058 | 0.03 |
| full/word/whole | 100 | 0.649 | 0.527 | 0.456 | 0.377 | 0.137 | 0.05 |
| full/word/whole | 200 | 0.656 | 0.419 | 0.409 | 0.370 | 0.124 | 0.07 |
| full/word/whole | 300 | 0.651 | 0.416 | 0.411 | 0.372 | 0.122 | 0.07 |
| full/word/whole | 500 | 0.645 | 0.427 | 0.415 | 0.376 | 0.122 | 0.07 |

Chosen by the selection score: **full/word/whole, k = 200** (real 0-517 micro F1 0.409).

## B: AI-call model (tuned cutoffs)

| setup | SVD k | selection score | real 0-49 micro | real 0-517 micro | real 0-517 macro | exact | medical recall |
|---|---|---|---|---|---|---|---|
| full/word/whole | none | 0.816 | 0.576 | 0.527 | 0.470 | 0.021 | 0.63 |
| full/word/whole | 100 | 0.717 | 0.689 | 0.645 | 0.540 | 0.222 | 0.40 |
| full/word/whole | 300 | 0.747 | 0.728 | 0.686 | 0.563 | 0.288 | 0.47 |
| full/word/whole | 600 | 0.769 | 0.749 | 0.697 | 0.577 | 0.274 | 0.51 |
| caller_only/word/chunks | none | 0.795 | 0.779 | 0.682 | 0.546 | 0.207 | 0.72 |
| caller_only/word/chunks | 100 | 0.721 | 0.733 | 0.655 | 0.514 | 0.170 | 0.78 |
| caller_only/word/chunks | 300 | 0.756 | 0.769 | 0.681 | 0.535 | 0.189 | 0.76 |
| caller_only/word/chunks | 600 | 0.783 | 0.773 | 0.679 | 0.538 | 0.183 | 0.76 |

Chosen by the selection score: **full/word/whole, k = none** (real 0-517 micro F1 0.527).

