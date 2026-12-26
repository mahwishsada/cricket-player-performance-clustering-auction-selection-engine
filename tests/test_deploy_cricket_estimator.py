import unittest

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


if __name__ == "__main__":
    unittest.main()
