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
    notebooks/
      colab_baseline.ipynb     clone + run the baseline in Colab, load real calls
      label_real_calls.ipynb   hand-label real calls, saves to Google Drive
    config.yaml              dataset names, data paths, label version

## Plan

1. Lock the labels (`labeling/GUIDE.md`) and calibrate on 20 calls together.
2. Hand-label the 518 real calls in Colab (`notebooks/label_real_calls.ipynb`). This is the test set.
3. Generate a larger AI-written training set of practice calls.
4. Train the TF-IDF + logistic regression model on the synthetic calls.
5. Test it on the hand-labelled real calls and report per-label scores.
6. Improve the model (tune thresholds, better features) and compare against the baseline.

See [baseline/README.md](baseline/README.md) for details and open questions.

## Data

| Data | Role | Where it lives |
|---|---|---|
| Real calls: [`spikecodes/911-call-transcripts`](https://huggingface.co/datasets/spikecodes/911-call-transcripts) (518) | Test set, hand-labelled | Loaded from Hugging Face with `datasets.load_dataset`, never committed |
| Hand labels for the real calls | Test labels | Google Drive: `MyDrive/Fall 2026 Quarter/CSEN240 – Machine Learning/dispather/data/` |
| Synthetic (AI-generated) calls | Training set | Small files in `baseline/` may be committed |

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
