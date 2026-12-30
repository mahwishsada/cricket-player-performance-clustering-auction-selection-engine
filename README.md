# Cricket Player Performance Clustering

[![Tests](https://github.com/mahwishsada/cricket-player-performance-clustering-auction-selection-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/mahwishsada/cricket-player-performance-clustering-auction-selection-engine/actions/workflows/tests.yml)

A small Python project that groups one-day international (ODI) batters with
K-Means, using their career batting statistics. It scales the statistics before
clustering so that large-number columns such as runs do not dominate smaller
metrics such as batting average.

This is unsupervised clustering, not a forecast of future performance, a
player-price predictor, or a substitute for cricket expertise. The script
assigns each input player to one of the requested groups; it does not train
against a target or report predictive accuracy. Cluster IDs are arbitrary
labels, so a larger ID does not mean a better player.

## Method and interpretation

The script standardizes the 12 numeric batting-statistic columns listed in
`deploy_cricket_estimator.py`, then fits scikit-learn K-Means with a fixed
random seed for reproducible results. Four clusters are used by default. The
elbow chart shows inertia for candidate cluster counts, but choosing a useful
count still requires interpretation; the chart does not establish that four
groups are objectively best.

The included dataset has 79 player records. With the default settings, the
script produces 79 cluster assignments and a summary of each group's size and
mean runs, batting average, and strike rate. These are descriptive summaries
of this input data, not evidence of future performance.

## Project files

- `deploy_cricket_estimator.py` — validates the CSV, creates clusters, and
  writes charts and results.
- `Cricket_Estimator.ipynb` — interactive walkthrough using the same loader and
  clustering code as the command-line tool.
- `cricket clean.csv` — the player statistics used by default.
- `requirements.txt` — Python packages needed to run the project.
- `tests/` — automated checks for input validation, reproducibility, cluster
  counts, and generated outputs.
- `.github/workflows/tests.yml` — runs the test suite on supported Python
  versions for pushes and pull requests.
- `LICENSE` and `LICENSE-DATA` — separate terms for the software and dataset.

## Licensing and attribution

The software and notebook are licensed under the MIT License (`LICENSE`). The
included batting-statistics CSV is separately licensed under Creative Commons
Attribution 4.0 International (`LICENSE-DATA`). When sharing or adapting the
dataset, provide attribution such as:

> Cricket batting statistics dataset, provided by Mahwish Sada, from
> [this repository](https://github.com/mahwishsada/cricket-player-performance-clustering-auction-selection-engine);
> licensed CC BY 4.0; no changes made.

The dataset license does not change the license of the software.

## Requirements

- Python 3.10 or newer
- pip

## Setup

Open a terminal in the project folder and run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
.venv\Scripts\Activate.ps1
```

## Run

With the default CSV and four clusters:

```bash
python deploy_cricket_estimator.py
```

To choose another cluster count or output location:

```bash
python deploy_cricket_estimator.py --clusters 3 --output-dir output
```

To use a different CSV, pass its path with `--input`. It must have a `Player`
column and the same batting-statistic columns as the included CSV.

The script writes these files to `output/` by default:

- `clustered_players.csv` — original records with a `cluster_id` column.
- `results.json` — cluster counts and average runs, batting average, and strike
  rate for each group.
- `elbow_method.png` — inertia by cluster count to help compare choices.
- `player_clusters.png` and `cluster_sizes.png` — visual summaries.

## Run the tests

With the virtual environment activated and dependencies installed:

```bash
python -m unittest discover -s tests -v
```

The GitHub Actions workflow runs this command on Python 3.10 and 3.12.
