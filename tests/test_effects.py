from __future__ import annotations

import unittest

import numpy as np

from src.effects import EffectsPipeline, floyd_steinberg, purple_palette
from src.settings import load_settings
from src.terminal_renderer import TerminalRenderer
from src.video_processor import VideoProcessor


class EffectsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scene = VideoProcessor(load_settings()).load_or_build()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.scene.close()

    def test_deterministic_frame_and_intro(self) -> None:
        pipeline = EffectsPipeline(load_settings())
        source = self.scene.frame(30)
        first = pipeline.process_luma(source, (424, 192), 30)
        second = pipeline.process_luma(source, (424, 192), 30)
        np.testing.assert_array_equal(first, second)
        black = pipeline.process_luma(source, (424, 192), 0)
        self.assertEqual(float(black.max()), 0.0)
        self.assertGreater(float(first.max()), 0.0)

    def test_all_optional_effects_can_be_disabled(self) -> None:
        settings = load_settings()
        settings.intro.enabled = False
        for name in (
            "scanlines",
            "film_grain",
            "digital_noise",
            "horizontal_glitch",
            "pixel_displacement",
            "brightness_flicker",
            "vignette",
            "dithering",
            "purple_monochrome",
            "digital_distortion",
        ):
            setattr(settings.effects, name, False)
        pipeline = EffectsPipeline(settings)
        np.testing.assert_array_equal(pipeline.palette[:, 0], pipeline.palette[:, 1])
        np.testing.assert_array_equal(pipeline.palette[:, 1], pipeline.palette[:, 2])
        luma = pipeline.process_luma(self.scene.frame(120), (212, 96), 120)
        rgb = pipeline.colorize(luma, 120)
        np.testing.assert_array_equal(rgb[..., 0], rgb[..., 1])
        np.testing.assert_array_equal(rgb[..., 1], rgb[..., 2])

    def test_palette_and_floyd_steinberg(self) -> None:
        palette = purple_palette()
        self.assertEqual(palette.shape, (256, 3))
        np.testing.assert_array_equal(palette[0], [0, 0, 0])
        self.assertGreater(int(palette[-1, 2]), int(palette[-1, 0]))
        image = np.random.default_rng(8).random((7, 9), dtype=np.float32)
        quantized = floyd_steinberg(image, levels=8)
        np.testing.assert_allclose(quantized * 7, np.rint(quantized * 7), atol=1e-6)
        self.assertTrue(np.all((quantized >= 0) & (quantized <= 1)))

    def test_vectorized_braille_matches_reference_per_cell(self) -> None:
        cells = np.random.default_rng(4).random((3, 5, 4, 2), dtype=np.float32)
        actual = TerminalRenderer._dither_braille_cells(cells)
        expected = np.stack(
            [[floyd_steinberg(cells[y, x], 2) >= 0.5 for x in range(5)] for y in range(3)]
        )
        np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
