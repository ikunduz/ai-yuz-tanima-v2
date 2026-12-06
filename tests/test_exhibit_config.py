import json
import tempfile
import unittest
from pathlib import Path

from src.config import AppConfig
from src.exhibit_config import apply_perception_settings, deep_merge, load_exhibit_config


class ExhibitConfigTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.root = Path(self.dir.name)
        self.defaults = self.root / "varsayilan.json"
        self.site = self.root / "deney.json"
        self.defaults.write_text(
            json.dumps({"texts": {"a": "A", "b": "B"}, "flow": {"solo": ["x", "y"]}, "perception": {"max_faces": 6}}),
            encoding="utf-8",
        )

    def tearDown(self):
        self.dir.cleanup()

    def test_site_file_overrides_only_what_it_names(self):
        self.site.write_text(json.dumps({"_aciklama": "not", "texts": {"b": "Yeni"}, "flow": {"solo": ["y"]}}), encoding="utf-8")
        merged, warnings = load_exhibit_config(self.defaults, self.site)
        self.assertEqual(warnings, [])
        self.assertEqual(merged["texts"], {"a": "A", "b": "Yeni"})
        self.assertEqual(merged["flow"]["solo"], ["y"], "lists are replaced, not merged")
        self.assertNotIn("_aciklama", merged)

    def test_broken_site_file_falls_back_to_defaults(self):
        self.site.write_text('{"texts": {"b": "eksik tirnak}}', encoding="utf-8")
        merged, warnings = load_exhibit_config(self.defaults, self.site)
        self.assertEqual(merged["texts"]["b"], "B")
        self.assertEqual(len(warnings), 1)

    def test_missing_site_file_is_fine(self):
        merged, warnings = load_exhibit_config(self.defaults, self.root / "yok.json")
        self.assertEqual((merged["texts"]["a"], warnings), ("A", []))

    def test_deep_merge_does_not_touch_inputs(self):
        base = {"a": {"b": 1}}
        deep_merge(base, {"a": {"b": 2}})
        self.assertEqual(base, {"a": {"b": 1}})

    def test_perception_settings_are_typed(self):
        config = apply_perception_settings(
            AppConfig(), {"perception": {"max_faces": "4", "camera_mjpg": 0, "unknown_key": 1, "_aciklama": "x"}}
        )
        self.assertEqual(config.max_faces, 4)
        self.assertIs(config.camera_mjpg, False)

    def test_repository_defaults_load(self):
        merged, warnings = load_exhibit_config()
        self.assertEqual(warnings, [])
        for key in ("server", "perception", "flow", "games", "texts", "audio", "display"):
            self.assertIn(key, merged)


if __name__ == "__main__":
    unittest.main()
