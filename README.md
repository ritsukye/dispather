# Dispather

We use multi-label Logistic Regression trained on text data (e.g., from call transcripts) to identify the primary situation to help dispatchers identify what appropriate/specialized responses are required for emergencies, whether that means social services, fire dispatchers, medical responders, road closures, or general updates.

Sort 911 call transcripts by which emergency responders they matter to
(police, social services, fire, medical, traffic, general update).
Text only. Everything is meant to run in Google Colab.

## Layout

    baseline/            v0 model: TF-IDF + one-vs-rest logistic regression
      make_synthetic_data.py   builds template-based synthetic transcripts
      synthetic_transcripts.csv  2,000 synthetic calls
      train_baseline.py        trains, evaluates, writes baseline_report.md
      baseline_report.md       latest results
    labeling/
      GUIDE.md                 the six locked labels, rules, worked example
      labeler.py               text-based labeling tool used by the notebook
      AI_ASSISTED_ANNOTATION.md  how calls 50-283 were AI-assisted, reviewed, and kept leak-free
      finalize_review.py       turns a reviewed proposal sheet into a new labels file (never overwrites)
    eval/
      build_eval_set.py        merges the hand-label files into labels_eval_v1.csv (the test set) and checks it
      evaluate_on_real.py      trains on a training CSV, scores it on the 518 real calls
    synthetic/
      generate_ai_calls.py     writes AI practice calls for training with Claude (needs an API key)
      ai_calls_v1.csv          1,956 practice calls already written by Claude (no API key needed)
      v2_cores/                155 hand-written scenario cores focused on police vs social services
      make_ai_calls_v2.py      wraps each core in realistic call filler -> ai_calls_v2.csv
      ai_calls_v2.csv          465 longer, messier practice calls (about 350 words, like real calls)
      review_sheet.py          makes a review spreadsheet for a human checker and applies the answers
    model/
      dispather_model.py       v1 model: per-label thresholds, caller-only text, char n-grams, chunked scoring
      compare_models.py        tries 8 setups, picks thresholds + setup on dev calls (50-517),
                               scores on the human-consensus test calls (0-49), saves the chosen model
      predict.py               labels new transcripts with a saved model
      compare_training_sets.py same setup, different training sets (e.g. v1 vs v1+v2)
      train_ensemble.py        v2 model: averages 7 setups, thresholds tuned on held-out AI calls only
                               (no real call used for any choice); saves dispather_ensemble.joblib
    notebooks/
      colab_baseline.ipynb     clone + run the baseline in Colab, load real calls
      label_real_calls.ipynb   hand-label real calls, saves to Google Drive
      eval_and_ai_training_data.ipynb  build the test set, score the baseline on real calls,
                               write AI training calls, retrain and compare
      improve_model.ipynb      plan step 6: compare model fixes, save dispather_model_v1.joblib
    config.yaml              dataset names, data paths, label version

## Plan

1. Lock the labels (`labeling/GUIDE.md`) and calibrate on 20 calls together. Done.
2. Hand-label the 518 real calls in Colab (`notebooks/label_real_calls.ipynb`). This is the test set. Done:
   `eval/build_eval_set.py` merges them into `labels_eval_v1.csv`.
3. Train on AI-written practice calls: `synthetic/ai_calls_v1.csv` (1,956 calls, ready to use), or generate a fresh set with `synthetic/generate_ai_calls.py` (needs an API key).
4. Train the TF-IDF + logistic regression model on the synthetic calls.
5. Test it on the hand-labelled real calls and report per-label scores (`eval/evaluate_on_real.py`).
   Steps 3-5 run in `notebooks/eval_and_ai_training_data.ipynb`.
6. Improve the model (tune thresholds, better features) and compare against the baseline:
   `notebooks/improve_model.ipynb` runs `model/compare_models.py`. Thresholds and the setup are chosen on
   calls 50-517 (dev); the 50 human-consensus calls (0-49) are the untouched test set.
7. Better practice calls for police vs social services: `synthetic/ai_calls_v2.csv`. Check whether they
   help with `python model/compare_training_sets.py DATA_DIR v1=synthetic/ai_calls_v1.csv
   v1+v2=synthetic/ai_calls_v1.csv+synthetic/ai_calls_v2.csv`. Human check of the AI labels:
   `python synthetic/review_sheet.py make synthetic/ai_calls_v2.csv review.xlsx`, then
   `python synthetic/review_sheet.py apply synthetic/ai_calls_v2.csv review.xlsx ai_calls_v2_reviewed.csv`.

8. Ensemble trained without peeking at any real call: `python model/train_ensemble.py DATA_DIR`.
   It averages seven setups and tunes one threshold per label on held-out AI calls (split by template,
   held-out calls rewritten into long real-call form without the dispatcher's "paramedics are on the way"
   line). On the human-consensus calls 0-49 it scores micro F1 0.74 / macro 0.57 (v0-style model: 0.58 / 0.27);
   medical recall goes from 0.11 to 0.68. Use it with `python model/predict.py DATA_DIR/dispather_ensemble.joblib ...`.
   Options: `--members logreg+svm` adds four calibrated linear SVMs (Ch 5); `--objective cost` picks each
   threshold by Bayes minimum risk (lecture 12) with the miss / false-alarm costs in `config.yaml`
   (`decision_costs`). With both, calls 0-49 score micro F1 0.79 and cost per call 1.74 (plain ensemble: 0.74,
   2.48); medical recall 0.81.

See [baseline/README.md](baseline/README.md) for details and open questions.

## Data

| Data | Role | Where it lives |
|---|---|---|
| Real calls: [`spikecodes/911-call-transcripts`](https://huggingface.co/datasets/spikecodes/911-call-transcripts) (518) | Test set, hand-labelled | Loaded from Hugging Face with `datasets.load_dataset`, never committed |
| Hand labels for the real calls | Test labels | Google Drive: `MyDrive/Fall 2026 Quarter/CSEN240 – Machine Learning/dispather/data/` |
| Merged test labels `labels_eval_v1.csv` | Test labels, one row per call | Google Drive data folder |
| Template calls `baseline/synthetic_transcripts.csv` | v0 training set | Committed |
| AI-written calls `ai_calls_v1.csv` | Training set | `synthetic/` in the repo, copied to the Drive data folder by the notebook |
| AI-written calls `ai_calls_v2.csv` | Training set, added to v1 | `synthetic/` in the repo |

Real calls and labels are sensitive: keep them out of git. `data/` is git-ignored,
and `config.yaml` holds the dataset names and paths. In Colab the notebook mounts
Google Drive and reads/writes `MyDrive/Fall 2026 Quarter/CSEN240 – Machine Learning/dispather/data/`.

## Run in Google Colab

1. Go to https://colab.research.google.com and choose **File > Open notebook > GitHub**.
2. Tick **Include private repos** (authorize Colab with GitHub the first time), search for
   `dispather`, and open `notebooks/colab_baseline.ipynb`.
   Or open directly: `https://colab.research.google.com/github/ritsukye/dispather/blob/main/notebooks/colab_baseline.ipynb`
3. In the notebook, **Runtime > Run all**.
   Since the repo is private, cell 1 will ask for a GitHub token to clone it
   (make a fine-grained, read-only token for this repo at https://github.com/settings/tokens).
4. Allow Google Drive access when the Drive cell asks.
5. To save notebook changes: **File > Save a copy in GitHub**.

## Run locally

    pip install -r requirements.txt
    python baseline/train_baseline.py baseline/synthetic_transcripts.csv baseline/baseline_report.md
