#!/usr/bin/env python3
"""Cluster cricket players by their one-day international batting statistics."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "cricket clean.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "output"
FEATURE_COLUMNS = [
    "Mat",
    "Inns",
    "NO",
    "Runs",
    "HS",
    "Ave",
    "BF",
    "SR",
    "100",
    "50",
    "0",
    "exp",
]
SUMMARY_COLUMNS = ["Runs", "Ave", "SR"]


def load_data(csv_path: Path) -> pd.DataFrame:
    """Read and validate the batting-statistics CSV."""
    data = pd.read_csv(csv_path)
    required_columns = ["Player", *FEATURE_COLUMNS]
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")
    if data.empty:
        raise ValueError("CSV contains no player records.")

    data["Player"] = (
        data["Player"]
        .fillna("")
        .astype(str)
        .str.replace("\u00a0", " ", regex=False)
        .str.strip()
    )
    data["HS"] = data["HS"].astype(str).str.replace("*", "", regex=False)
    if data["Player"].eq("").any():
        raise ValueError("CSV contains a player record with an empty name.")

    for column in FEATURE_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    invalid_stats = data[FEATURE_COLUMNS].isna() | data[FEATURE_COLUMNS].isin(
        [float("inf"), float("-inf")]
    )
    invalid_rows = invalid_stats.any(axis=1)
    if invalid_rows.any():
        rows = ", ".join(str(index + 2) for index in data.index[invalid_rows][:5])
        raise ValueError(
            f"CSV has missing, non-numeric, or non-finite statistics on row(s): {rows}"
        )
    return data


def cluster_players(data: pd.DataFrame, n_clusters: int) -> tuple[pd.DataFrame, float]:
    """Scale batting statistics and assign each player to a K-Means cluster."""
    if n_clusters < 2:
        raise ValueError("The number of clusters must be at least 2.")
    if n_clusters > len(data):
        raise ValueError(
            f"Cannot create {n_clusters} clusters from only {len(data)} player records."
        )

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(data[FEATURE_COLUMNS])
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    result = data.copy()
    result["cluster_id"] = model.fit_predict(scaled_features)
    return result, model.inertia_


def save_elbow_plot(data: pd.DataFrame, output_dir: Path) -> None:
    """Save an inertia chart to help compare possible cluster counts."""
    scaled_features = StandardScaler().fit_transform(data[FEATURE_COLUMNS])
    max_clusters = min(8, len(data))
    cluster_counts = range(1, max_clusters + 1)
    inertias = [
        KMeans(n_clusters=count, random_state=42, n_init=10)
        .fit(scaled_features)
        .inertia_
        for count in cluster_counts
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(cluster_counts), inertias, marker="o")
    ax.set(
        title="Choosing a Cluster Count (Elbow Method)",
        xlabel="Number of clusters",
        ylabel="Inertia",
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "elbow_method.png", dpi=150)
    plt.close(fig)


def save_cluster_plots(data: pd.DataFrame, output_dir: Path) -> None:
    """Save a batting-performance scatter plot and cluster-size chart."""
    fig, ax = plt.subplots(figsize=(9, 6))
    points = ax.scatter(
        data["Runs"],
        data["Ave"],
        c=data["cluster_id"],
        cmap="viridis",
        alpha=0.8,
    )
    ax.set(
        title="Player Clusters: Runs vs Batting Average",
        xlabel="Runs",
        ylabel="Batting average",
    )
    fig.colorbar(points, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(output_dir / "player_clusters.png", dpi=150)
    plt.close(fig)

    counts = data["cluster_id"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    counts.plot(kind="bar", ax=ax, color="steelblue")
    ax.set(title="Players per Cluster", xlabel="Cluster", ylabel="Number of players")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "cluster_sizes.png", dpi=150)
    plt.close(fig)


def save_results(data: pd.DataFrame, output_dir: Path, inertia: float) -> None:
    """Write clustered player data and a compact JSON summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(output_dir / "clustered_players.csv", index=False)

    summary = []
    for cluster_id, players in data.groupby("cluster_id", sort=True):
        means = players[SUMMARY_COLUMNS].mean()
        summary.append(
            {
                "cluster_id": int(cluster_id),
                "player_count": int(len(players)),
                "mean_runs": round(float(means["Runs"]), 2),
                "mean_batting_average": round(float(means["Ave"]), 2),
                "mean_strike_rate": round(float(means["SR"]), 2),
            }
        )

    results = {
        "player_count": int(len(data)),
        "cluster_count": int(data["cluster_id"].nunique()),
        "inertia": round(float(inertia), 2),
        "cluster_summary": summary,
    }
    with (output_dir / "results.json").open("w", encoding="utf-8") as result_file:
        json.dump(results, result_file, indent=2)
        result_file.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Group players by their one-day international batting statistics."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to the player statistics CSV (default: {DEFAULT_INPUT.name})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for result files (default: output/)",
    )
    parser.add_argument(
        "--clusters",
        type=int,
        default=4,
        help="Number of player groups to create (default: 4)",
    )
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"input CSV not found: {args.input}")

    data = load_data(args.input)
    clustered_data, inertia = cluster_players(data, args.clusters)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_elbow_plot(data, args.output_dir)
    save_cluster_plots(clustered_data, args.output_dir)
    save_results(clustered_data, args.output_dir, inertia)

    print(f"Analyzed {len(clustered_data)} players in {args.clusters} clusters.")
    print(f"Results and charts saved to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
