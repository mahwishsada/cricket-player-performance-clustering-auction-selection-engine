# Cricket Player Performance Clustering

A small Python project that groups one-day international (ODI) batters with
K-Means, using their career batting statistics. It scales the statistics before
clustering so that large-number columns such as runs do not dominate smaller
metrics such as batting average.

This is an exploratory analysis, not a player-price predictor or a substitute
for cricket expertise. Cluster numbers are arbitrary labels; they do not mean
that one group is inherently better than another.

## Project files

- `deploy_cricket_estimator.py` — loads the CSV, creates clusters, and writes
  charts and results.
- `cricket clean.csv` — the player statistics used by default.
- `requirements.txt` — Python packages needed to run the project.
- `tests/` — automated checks for CSV loading and clustering.

The CSV contains batting statistics only. Before making this repository public,
check that you have permission to share the data and add its source here.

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
