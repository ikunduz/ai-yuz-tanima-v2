import json
import tempfile
import unittest
from pathlib import Path

from src.visitor_counter import CounterStore, PeopleCounter

BOX_A = (100.0, 100.0, 200.0, 220.0)
BOX_B = (600.0, 100.0, 700.0, 220.0)


class PeopleCounterTest(unittest.TestCase):
    def run_frames(self, counter, faces, start_ms, end_ms, step_ms=100):
        visitors = 0
        for t in range(start_ms, end_ms + 1, step_ms):
            visitors += counter.update(faces, t)
        return visitors

    def test_count_settles_before_it_changes(self):
        counter = PeopleCounter()
        self.run_frames(counter, [(1, BOX_A)], 0, 1000)
        self.assertEqual(counter.count, 0, "present 600 ms + settle 500 ms not reached yet")
        self.run_frames(counter, [(1, BOX_A)], 1100, 1200)
        self.assertEqual(counter.count, 1)

    def test_one_dropped_frame_does_not_flicker(self):
        counter = PeopleCounter()
        self.run_frames(counter, [(1, BOX_A), (2, BOX_B)], 0, 2000)
        self.assertEqual(counter.count, 2)
        counter.update([(1, BOX_A)], 2100)
        counter.update([(1, BOX_A), (3, BOX_B)], 2200)
        self.assertEqual(counter.count, 2)

    def test_visitor_counted_once_after_dwell(self):
        counter = PeopleCounter()
        self.assertEqual(self.run_frames(counter, [(1, BOX_A)], 0, 1400), 0)
        self.assertEqual(self.run_frames(counter, [(1, BOX_A)], 1500, 5000), 1)

    def test_passer_by_is_not_a_visitor(self):
        counter = PeopleCounter()
        self.assertEqual(self.run_frames(counter, [(1, BOX_A)], 0, 1000), 0)
        self.assertEqual(self.run_frames(counter, [], 1100, 3000), 0)

    def test_broken_track_at_same_place_is_same_person(self):
        counter = PeopleCounter()
        self.assertEqual(self.run_frames(counter, [(1, BOX_A)], 0, 2000), 1)
        counter.update([], 2100)
        self.assertEqual(self.run_frames(counter, [(7, BOX_A)], 2500, 6000), 0)

    def test_new_person_elsewhere_counts(self):
        counter = PeopleCounter()
        self.run_frames(counter, [(1, BOX_A)], 0, 2000)
        counter.update([], 2100)
        self.assertEqual(self.run_frames(counter, [(8, BOX_B)], 2200, 5000), 1)


class CounterStoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "sayac.json"
        self.day = "2026-12-06"

    def tearDown(self):
        self.dir.cleanup()

    def store(self):
        return CounterStore(self.path, today=lambda: self.day, save_every_s=10.0)

    def test_counts_and_record_persist(self):
        store = self.store()
        store.add_visitors(3)
        self.assertTrue(store.report_group(4))
        self.assertFalse(store.report_group(3))
        store.maybe_save(0.0, force=True)
        again = self.store()
        self.assertEqual(again.snapshot(), {"date": self.day, "today": 3, "groupRecord": 4, "total": 3})

    def test_new_day_resets_today_only(self):
        store = self.store()
        store.add_visitors(5)
        store.report_group(6)
        self.day = "2026-12-07"
        snap = store.snapshot()
        self.assertEqual((snap["today"], snap["groupRecord"], snap["total"]), (0, 0, 5))
        self.assertTrue(store.report_group(2))

    def test_saves_are_throttled(self):
        store = self.store()
        store.add_visitors(1)
        store.maybe_save(100.0)
        self.assertTrue(self.path.exists())
        store.add_visitors(1)
        store.maybe_save(105.0)
        self.assertEqual(json.loads(self.path.read_text())["visitors_today"], 1)
        store.maybe_save(111.0)
        self.assertEqual(json.loads(self.path.read_text())["visitors_today"], 2)

    def test_broken_file_starts_from_zero(self):
        self.path.write_text("{bozuk", encoding="utf-8")
        self.assertEqual(self.store().snapshot()["total"], 0)


if __name__ == "__main__":
    unittest.main()
