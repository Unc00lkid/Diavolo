from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.settings import load_settings
from src.video_processor import VideoProcessor


class VideoCacheTests(unittest.TestCase):
    def test_real_source_metadata_and_cache_reuse(self) -> None:
        settings = load_settings()
        with patch("cv2.VideoCapture", side_effect=AssertionError("cache unexpectedly decoded video")):
            scene = VideoProcessor(settings).load_or_build()
        try:
            self.assertEqual(scene.metadata.width, 848)
            self.assertEqual(scene.metadata.height, 480)
            self.assertEqual(scene.metadata.fps, 30.0)
            self.assertEqual(scene.metadata.frame_count, 737)
            self.assertEqual(scene.frames.shape, (737, 480, 848))
            self.assertEqual(scene.frames.dtype, np.uint8)
            self.assertFalse(np.array_equal(scene.frame(120), scene.frame(441)))
        finally:
            scene.close()

    def test_cached_frames_match_original_decode_order(self) -> None:
        settings = load_settings()
        scene = VideoProcessor(settings).load_or_build()
        capture = cv2.VideoCapture(str(settings.scene_path))
        try:
            for index in (0, 120, 441, 651):
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, bgr = capture.read()
                self.assertTrue(ok)
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                expected = np.rint(
                    rgb[..., 0].astype(np.float32) * 0.2126
                    + rgb[..., 1].astype(np.float32) * 0.7152
                    + rgb[..., 2].astype(np.float32) * 0.0722
                ).clip(0, 255).astype(np.uint8)
                np.testing.assert_array_equal(scene.frame(index), expected)
        finally:
            capture.release()
            scene.close()


if __name__ == "__main__":
    unittest.main()
