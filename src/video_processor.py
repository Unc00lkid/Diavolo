from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import cv2
import numpy as np
from numpy.lib.format import open_memmap

from .settings import AppSettings
from .utils import atomic_json_write, file_sha256

CACHE_VERSION = 2


@dataclass(frozen=True, slots=True)
class VideoMetadata:
    width: int
    height: int
    fps: float
    frame_count: int
    duration: float
    source_sha256: str


class SceneCache:
    """Read-only, memory-mapped luminance frames in original presentation order."""

    def __init__(self, cache_dir: Path, metadata: VideoMetadata):
        self.cache_dir = cache_dir
        self.metadata = metadata
        self._frames: np.memmap | None = None

    @property
    def frames(self) -> np.memmap:
        if self._frames is None:
            self._frames = np.load(self.cache_dir / "luma.npy", mmap_mode="r")
        return self._frames

    def frame(self, index: int) -> np.ndarray:
        return self.frames[max(0, min(index, self.metadata.frame_count - 1))]

    def close(self) -> None:
        if self._frames is not None:
            mmap = getattr(self._frames, "_mmap", None)
            if mmap is not None:
                mmap.close()
            self._frames = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class VideoProcessor:
    def __init__(self, settings: AppSettings):
        self.settings = settings
        self.source = settings.scene_path
        self.cache_dir = settings.cache_dir

    def load_or_build(
        self,
        progress: Callable[[int, int], None] | None = None,
        force_rebuild: bool = False,
    ) -> SceneCache:
        if not self.source.is_file():
            raise FileNotFoundError(
                f"Scene video not found: {self.source}. Put scene.mp4 in assets/reference/."
            )
        digest = file_sha256(self.source)
        cached = None if force_rebuild else self._read_valid_cache(digest)
        if cached is not None:
            return cached
        return self._build(digest, progress)

    def _read_valid_cache(self, digest: str) -> SceneCache | None:
        import json

        manifest_path = self.cache_dir / "manifest.json"
        frames_path = self.cache_dir / "luma.npy"
        try:
            with manifest_path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            if raw.get("cache_version") != CACHE_VERSION or raw.get("source_sha256") != digest:
                return None
            metadata = VideoMetadata(
                width=int(raw["width"]),
                height=int(raw["height"]),
                fps=float(raw["fps"]),
                frame_count=int(raw["frame_count"]),
                duration=float(raw["duration"]),
                source_sha256=digest,
            )
            if min(metadata.width, metadata.height, metadata.frame_count) <= 0 or metadata.fps <= 0:
                return None
            frames = np.load(frames_path, mmap_mode="r")
            expected = (metadata.frame_count, metadata.height, metadata.width)
            if frames.shape != expected or frames.dtype != np.uint8:
                return None
            del frames
            return SceneCache(self.cache_dir, metadata)
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return None

    def _build(self, digest: str, progress: Callable[[int, int], None] | None) -> SceneCache:
        capture = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"OpenCV/FFmpeg cannot open {self.source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        reported_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0 or fps <= 0:
            capture.release()
            raise RuntimeError("The scene has invalid video metadata")

        # Probe the exact count rather than trusting a possibly inaccurate container field.
        first_bgr = None
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if count == 0:
                first_bgr = frame
                if frame.shape[:2] != (height, width):
                    height, width = frame.shape[:2]
            count += 1
        if count == 0 or first_bgr is None:
            capture.release()
            raise RuntimeError("The scene contains no decodable frames")
        if reported_count and abs(reported_count - count) > 2:
            # The actual decode remains authoritative.
            reported_count = count
        capture.release()

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        temporary = self.cache_dir / ".luma.building.npy"
        try:
            output = open_memmap(temporary, mode="w+", dtype=np.uint8, shape=(count, height, width))
            capture = cv2.VideoCapture(str(self.source), cv2.CAP_FFMPEG)
            index = 0
            while True:
                ok, bgr = capture.read()
                if not ok:
                    break
                # OpenCV's coefficients are converted to their Rec.709 equivalents below.
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                luma = np.rint(
                    rgb[..., 0].astype(np.float32) * 0.2126
                    + rgb[..., 1].astype(np.float32) * 0.7152
                    + rgb[..., 2].astype(np.float32) * 0.0722
                )
                output[index] = np.clip(luma, 0, 255).astype(np.uint8)
                index += 1
                if progress is not None:
                    progress(index, count)
            capture.release()
            if index != count:
                raise RuntimeError(f"Unstable decode: expected {count} frames, got {index}")
            output.flush()
            del output
            os.replace(temporary, self.cache_dir / "luma.npy")
        except BaseException:
            capture.release()
            try:
                temporary.unlink()
            except FileNotFoundError:
                pass
            raise

        metadata = VideoMetadata(width, height, fps, count, count / fps, digest)
        atomic_json_write(
            self.cache_dir / "manifest.json",
            {
                "cache_version": CACHE_VERSION,
                "source": self.source.name,
                "source_sha256": digest,
                "width": width,
                "height": height,
                "fps": fps,
                "frame_count": count,
                "duration": count / fps,
                "format": "uint8 Rec.709 luma, native frame order",
            },
        )
        return SceneCache(self.cache_dir, metadata)
