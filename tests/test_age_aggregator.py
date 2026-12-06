import unittest

from src.age_aggregator import (
    AgeAggregator,
    AgeAggregatorSettings,
    age_sample_weight,
    weighted_median,
)


class WeightedMedianTest(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(weighted_median([]))

    def test_heavy_sample_wins(self):
        self.assertEqual(weighted_median([(20, 0.1), (30, 1.0), (60, 0.1)]), 30)

    def test_outlier_does_not_drag(self):
        samples = [(31, 1.0), (30, 1.0), (32, 1.0), (80, 1.0)]
        self.assertIn(weighted_median(samples), (31, 31.5, 32))


class SampleWeightTest(unittest.TestCase):
    def test_neutral_frontal_big_face_is_best(self):
        best = age_sample_weight(200, 0.0, 0.0, 0.0, 0.0, 0.0)
        smiling = age_sample_weight(200, 0.0, 0.0, 0.9, 0.5, 0.0)
        small = age_sample_weight(64, 0.0, 0.0, 0.0, 0.0, 0.0)
        turned = age_sample_weight(200, 0.3, 0.0, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(best, 1.0)
        self.assertLess(smiling, best)
        self.assertGreater(smiling, 0.05)  # smiling still counts
        self.assertLess(small, best)
        self.assertLess(turned, best)

    def test_never_zero(self):
        self.assertGreaterEqual(age_sample_weight(10, 1.0, 90, 1.0, 1.0, 1.0), 0.05)


class AggregatorTest(unittest.TestCase):
    def setUp(self):
        self.agg = AgeAggregator(
            AgeAggregatorSettings(window=12, change_years=2.0, lock_samples=6, lock_weight=3.0, lock_ms=1500)
        )

    def test_first_sample_is_shown_immediately(self):
        self.agg.add(27.0, 0.3, 0)
        self.assertEqual(self.agg.state, "first")
        self.assertEqual(self.agg.display, 27.0)

    def test_small_changes_do_not_move_display(self):
        self.agg.add(27.0, 1.0, 0)
        self.agg.add(28.0, 1.0, 100)
        self.agg.add(28.5, 1.0, 200)
        self.assertEqual(self.agg.display, 27.0)

    def test_clear_change_moves_display(self):
        self.agg.add(20.0, 0.2, 0)
        for t in range(1, 4):
            self.agg.add(30.0, 1.0, t * 100)
        self.assertEqual(self.agg.display, 30.0)

    def test_locks_after_enough_good_evidence(self):
        for i in range(6):
            self.agg.add(35.0 + (i % 2), 0.8, i * 300)
        self.assertTrue(self.agg.locked)
        self.assertEqual(self.agg.state, "locked")
        locked_value = self.agg.display
        self.agg.add(45.0, 1.0, 2000)  # one wild sample changes nothing
        self.assertEqual(self.agg.display, locked_value)

    def test_does_not_lock_too_early(self):
        for i in range(6):
            self.agg.add(35.0, 1.0, i * 100)  # only 500 ms of evidence
        self.assertFalse(self.agg.locked)

    def test_new_person_on_same_track_resets(self):
        for i in range(6):
            self.agg.add(40.0, 1.0, i * 300)
        self.assertTrue(self.agg.locked)
        for i in range(6):
            self.agg.add(8.0, 1.0, 3000 + i * 300)
        self.assertFalse(self.agg.locked)
        self.assertAlmostEqual(self.agg.display, 8.0)


if __name__ == "__main__":
    unittest.main()
