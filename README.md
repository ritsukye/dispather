# Dispather

Sort 911 call transcripts by which emergency responders they matter to
(police, social services, fire, medical, traffic, general update).
Text only. Everything is meant to run in Google Colab.

## Layout

    baseline/            v0 model: TF-IDF + one-vs-rest logistic regression
      make_synthetic_data.py   builds template-based synthetic transcripts
      synthetic_transcripts.csv  2,000 synthetic calls
      train_baseline.py        trains, evaluates, writes baseline_report.md
      baseline_report.md       latest results
    notebooks/
      colab_baseline.ipynb     clone + run the baseline in Colab

See [baseline/README.md](baseline/README.md) for details and open questions.

## Run in Google Colab

1. Go to https://colab.research.google.com and choose **File > Open notebook > GitHub**.
2. Tick **Include private repos** (authorize Colab with GitHub the first time), search for
   `dispather`, and open `notebooks/colab_baseline.ipynb`.
   Or open directly: `https://colab.research.google.com/github/<your-username>/dispather/blob/main/notebooks/colab_baseline.ipynb`
3. In cell 1 set `GH_USER` to your GitHub username, then **Runtime > Run all**.
   Since the repo is private, cell 1 will ask for a GitHub token to clone it
   (make a fine-grained, read-only token for this repo at https://github.com/settings/tokens).
4. To save notebook changes: **File > Save a copy in GitHub**.

## Run locally

    pip install -r requirements.txt
    python baseline/train_baseline.py baseline/synthetic_transcripts.csv baseline/baseline_report.md
