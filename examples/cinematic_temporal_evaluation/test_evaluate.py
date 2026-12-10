import unittest
from evaluate import analyze, calibrate, distance


class TemporalTests(unittest.TestCase):
    def test_distance(self):
        self.assertAlmostEqual(distance([1, 0], [1, 0]), 0)
        self.assertAlmostEqual(distance([1, 0], [-1, 0]), 2)
        with self.assertRaises(ValueError):
            distance([0, 0], [1, 0])

    def test_shot_boundary(self):
        clips = [{"timestamp_seconds": i, "shot_id": shot, "embedding": emb}
                 for i, (shot, emb) in enumerate([("a", [1, 0]), ("a", [-1, 0]), ("b", [1, 0])])]
        rows = analyze(clips, .5)["comparisons"]
        self.assertTrue(rows[0]["review_candidate"])
        self.assertTrue(rows[1]["shot_boundary"])
        self.assertIsNone(rows[1]["distance"])

    def test_calibration(self):
        result = calibrate([{"distance": .2, "anomaly": False}, {"distance": 1.2, "anomaly": True}],
                           [.1, .5, 1.5])
        self.assertEqual(result["threshold"], .5)


if __name__ == "__main__":
    unittest.main()
