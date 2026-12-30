import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from deploy_cricket_estimator import DEFAULT_INPUT, cluster_players, load_data


class CricketEstimatorTests(unittest.TestCase):
    def test_loads_included_csv_and_converts_not_out_high_scores(self):
        data = load_data(DEFAULT_INPUT)

        self.assertEqual(len(data), 79)
        self.assertEqual(data["Player"].iloc[0], "SR Tendulkar (INDIA)")
        self.assertEqual(data["HS"].iloc[0], 200)
        self.assertFalse(data.isna().any().any())

    def test_clusters_every_player_into_requested_number_of_groups(self):
        data = load_data(DEFAULT_INPUT)

        clustered_data, inertia = cluster_players(data, n_clusters=4)

        self.assertEqual(len(clustered_data), len(data))
        self.assertEqual(clustered_data["cluster_id"].nunique(), 4)
        self.assertGreaterEqual(inertia, 0)

    def test_clustering_is_reproducible(self):
        data = load_data(DEFAULT_INPUT)

        first, _ = cluster_players(data, n_clusters=4)
        second, _ = cluster_players(data, n_clusters=4)

        self.assertEqual(first["cluster_id"].tolist(), second["cluster_id"].tolist())

    def test_rejects_invalid_cluster_counts(self):
        data = load_data(DEFAULT_INPUT)

        for cluster_count in (1, len(data) + 1):
            with self.subTest(cluster_count=cluster_count):
                with self.assertRaises(ValueError):
                    cluster_players(data, n_clusters=cluster_count)

    def test_rejects_empty_player_names_and_non_finite_statistics(self):
        data = load_data(DEFAULT_INPUT).head(2)

        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "invalid.csv"
            for player_name, runs in (("", 100), ("Player", float("inf"))):
                invalid_data = data.copy()
                invalid_data["Runs"] = invalid_data["Runs"].astype(float)
                invalid_data.loc[invalid_data.index[0], "Player"] = player_name
                invalid_data.loc[invalid_data.index[0], "Runs"] = runs
                invalid_data.to_csv(csv_path, index=False)

                with self.subTest(player_name=player_name, runs=runs):
                    with self.assertRaises(ValueError):
                        load_data(csv_path)

    def test_cli_writes_assignments_summary_and_charts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "output"
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parents[1] / "deploy_cricket_estimator.py"),
                    "--output-dir",
                    str(output_dir),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            expected_files = {
                "clustered_players.csv",
                "results.json",
                "elbow_method.png",
                "player_clusters.png",
                "cluster_sizes.png",
            }
            self.assertEqual({path.name for path in output_dir.iterdir()}, expected_files)
            results = json.loads((output_dir / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["player_count"], 79)
            self.assertEqual(results["cluster_count"], 4)
            self.assertEqual(
                sum(group["player_count"] for group in results["cluster_summary"]), 79
            )

    def test_notebook_code_cells_are_valid_python(self):
        notebook_path = Path(__file__).resolve().parents[1] / "Cricket_Estimator.ipynb"
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))

        for cell_number, cell in enumerate(notebook["cells"]):
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                with self.subTest(cell_number=cell_number):
                    compile(source, f"{notebook_path}:cell-{cell_number}", "exec")


if __name__ == "__main__":
    unittest.main()
