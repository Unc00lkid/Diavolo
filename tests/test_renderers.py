from __future__ import annotations

import re
import unittest

from src.settings import load_settings
from src.terminal import TerminalSize
from src.terminal_renderer import TerminalRenderer
from src.video_processor import VideoProcessor


class FakeTerminal:
    def __init__(self, columns: int = 100, rows: int = 32):
        self._size = TerminalSize(columns, rows, 8, 16)
        self.data = ""
        self.clears = 0

    def size(self) -> TerminalSize:
        return self._size

    def clear(self) -> None:
        self.clears += 1
        self.data = ""

    def write(self, data: str | bytes) -> None:
        self.data += data.decode() if isinstance(data, bytes) else data


class RendererTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = VideoProcessor(load_settings()).load_or_build()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.scene.close()

    def test_terminal_is_unicode_truecolor_not_graphics_protocol(self) -> None:
        sink = FakeTerminal(120, 36)
        renderer = TerminalRenderer(sink, load_settings(), self.scene.metadata.width, self.scene.metadata.height)
        renderer.render(self.scene.frame(441), 441)
        self.assertGreater(renderer.last_braille_cells, 100)
        self.assertGreater(renderer.last_halfblock_cells, 100)
        self.assertIn("▀", sink.data)
        self.assertRegex(sink.data, r"[\\u2800-\\u28ff]")
        self.assertIn("\x1b[38;2;", sink.data)
        self.assertIn("\x1b[48;2;", sink.data)
        self.assertNotIn("\x1b_G", sink.data)
        self.assertTrue(sink.data.startswith("\x1b[?2026h"))

    def test_aspect_ratio_is_preserved(self) -> None:
        sink = FakeTerminal()
        renderer = TerminalRenderer(sink, load_settings(), 848, 384)
        renderer.resize()
        assert renderer.layout is not None
        ratio = (renderer.layout.columns * 8) / (renderer.layout.rows * 16)
        self.assertAlmostEqual(ratio, 848 / 384, delta=0.04)


if __name__ == "__main__":
    unittest.main()
