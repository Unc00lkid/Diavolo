from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.settings import load_settings


class SettingsTests(unittest.TestCase):
    def test_unknown_config_option_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            path.write_text(json.dumps({"effects": {"unknown": True}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown"):
                load_settings(path)

    def test_terminal_is_the_only_default_and_loop_is_enabled(self) -> None:
        settings = load_settings()
        self.assertEqual(settings.video.default_mode, "terminal")
        self.assertTrue(settings.video.loop)


if __name__ == "__main__":
    unittest.main()
