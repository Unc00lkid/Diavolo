from __future__ import annotations

import cv2
import numpy as np

from .settings import AppSettings
from .utils import clamp, smoothstep

# A measured, restrained interpretation of style.mp4: neutral blacks, muted
# violet mids and slightly desaturated lavender highlights.
_PURPLE_ANCHORS = np.array(
    [
        [0, 0, 0],
        [20, 9, 29],
        [67, 37, 83],
        [132, 91, 148],
        [190, 158, 197],
        [235, 221, 237],
    ],
    dtype=np.float32,
)
_PURPLE_POSITIONS = np.array([0.0, 0.08, 0.30, 0.58, 0.82, 1.0])
_BAYER_4 = np.array(
    [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]],
    dtype=np.float32,
)


def purple_palette() -> np.ndarray:
    """Return a 256-entry RGB LUT shared by both rendering modes."""
    positions = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    channels = [np.interp(positions, _PURPLE_POSITIONS, _PURPLE_ANCHORS[:, c]) for c in range(3)]
    return np.rint(np.stack(channels, axis=1)).astype(np.uint8)


def floyd_steinberg(image: np.ndarray, levels: int = 2) -> np.ndarray:
    """Serpentine Floyd–Steinberg quantization to uniformly spaced levels.

    Input and output are float32 in [0, 1]. Serpentine traversal avoids the
    directional bias that is especially visible in large Braille surfaces.
    """
    if levels < 2:
        raise ValueError("Floyd–Steinberg requires at least two levels")
    source = np.asarray(image, dtype=np.float32)
    if source.ndim != 2:
        raise ValueError("Floyd–Steinberg expects a two-dimensional image")
    work = np.clip(source, 0.0, 1.0).copy()
    height, width = work.shape
    output = np.empty_like(work)
    divisor = float(levels - 1)
    for y in range(height):
        left_to_right = y % 2 == 0
        columns = range(width) if left_to_right else range(width - 1, -1, -1)
        for x in columns:
            old = float(work[y, x])
            new = round(old * divisor) / divisor
            output[y, x] = new
            error = old - new
            if left_to_right:
                if x + 1 < width:
                    work[y, x + 1] += error * 0.4375
                if y + 1 < height:
                    if x > 0:
                        work[y + 1, x - 1] += error * 0.1875
                    work[y + 1, x] += error * 0.3125
                    if x + 1 < width:
                        work[y + 1, x + 1] += error * 0.0625
            else:
                if x > 0:
                    work[y, x - 1] += error * 0.4375
                if y + 1 < height:
                    if x + 1 < width:
                        work[y + 1, x + 1] += error * 0.1875
                    work[y + 1, x] += error * 0.3125
                    if x > 0:
                        work[y + 1, x - 1] += error * 0.0625
    return output


class EffectsPipeline:
    def __init__(self, settings: AppSettings):
        self.settings = settings.effects
        self.intro = settings.intro
        self._palette = purple_palette()
        gray = np.arange(256, dtype=np.uint8)
        self._gray_palette = np.column_stack((gray, gray, gray))
        self._vignette_shape: tuple[int, int] | None = None
        self._vignette_mask: np.ndarray | None = None

    @property
    def palette(self) -> np.ndarray:
        return self._palette if self.settings.purple_monochrome else self._gray_palette

    def process_luma(
        self,
        source: np.ndarray,
        size: tuple[int, int],
        frame_index: int,
        activity: float = 0.0,
        apply_intro: bool = True,
        ordered_dither: bool = True,
        fps: float = 30.0,
    ) -> np.ndarray:
        """Resize and stylize one original frame, returning float32 luminance."""
        width, height = size
        if width < 2 or height < 2:
            raise ValueError("Effect output must be at least 2×2 pixels")
        interpolation = cv2.INTER_AREA if source.shape[1] > width or source.shape[0] > height else cv2.INTER_CUBIC
        resized = cv2.resize(source, (width, height), interpolation=interpolation)
        image = resized.astype(np.float32) * np.float32(1.0 / 255.0)
        del resized

        # Fixed scene-wide levels prevent brightness pumping between camera cuts.
        image = np.clip((image - 0.010) / 0.94, 0.0, 1.0)
        image = np.clip(
            (image - 0.20) * self.settings.contrast + 0.20,
            0.0,
            1.0,
        )
        image = np.clip(image * self.settings.brightness, 0.0, 1.0)

        reveal = 1.0
        intro_active = apply_intro and self.intro.enabled
        if intro_active:
            seconds = frame_index / fps
            reveal = smoothstep(0.0, max(0.001, self.intro.duration), seconds)
            blur_sigma = self.intro.initial_blur * (1.0 - reveal)
            if blur_sigma > 0.15:
                image = cv2.GaussianBlur(image, (0, 0), blur_sigma)

        rng = np.random.default_rng(self.settings.seed + frame_index * 1009)
        activity = clamp(activity * 3.5)
        intro_boost = 1.0
        if intro_active:
            intro_boost += (self.intro.glitch_boost - 1.0) * (1.0 - reveal)
        burst = activity > 0.20 or rng.random() < min(0.85, 0.055 * intro_boost + activity * 0.40)

        if self.settings.horizontal_glitch and self.settings.glitch_strength > 0:
            image = self._horizontal_glitch(image, rng, burst, activity, intro_boost)
        if self.settings.pixel_displacement and self.settings.displacement_strength > 0:
            image = self._pixel_displacement(image, rng, burst, intro_boost)
        if self.settings.film_grain and self.settings.grain_strength > 0:
            strength = self.settings.grain_strength * (0.75 + 0.25 * intro_boost)
            image += rng.normal(0.0, strength, image.shape).astype(np.float32)
        if self.settings.digital_noise and self.settings.noise_strength > 0:
            image = self._digital_noise(image, rng, burst, intro_boost)
        if self.settings.brightness_flicker and self.settings.flicker_strength > 0:
            wave = np.sin(frame_index * 2.173) * 0.55 + float(rng.uniform(-0.45, 0.45))
            image *= 1.0 + wave * self.settings.flicker_strength
        if self.settings.vignette and self.settings.vignette_strength > 0:
            image *= self._get_vignette(image.shape)
        if self.settings.scanlines and self.settings.scanline_strength > 0:
            # Three-pixel period remains visible after terminal downsampling.
            rows = np.arange(height, dtype=np.float32)[:, None]
            lines = 1.0 - self.settings.scanline_strength * (0.5 + 0.5 * np.cos(rows * 2.0943951))
            image *= lines
        if ordered_dither and self.settings.dithering and self.settings.dithering_strength > 0:
            pattern = np.tile(
                _BAYER_4,
                ((height + 3) // 4, (width + 3) // 4),
            )[:height, :width]
            image += ((pattern + 0.5) / 16.0 - 0.5) * (self.settings.dithering_strength / 255.0)
        image = np.clip(image, 0.0, 1.0)
        if intro_active:
            if frame_index < self.intro.black_frames:
                image.fill(0.0)
            else:
                image *= reveal
        return image

    def colorize(self, image: np.ndarray, frame_index: int, activity: float = 0.0) -> np.ndarray:
        indices = np.rint(np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
        if self.settings.purple_monochrome:
            rgb = self._palette[indices]
        else:
            rgb = np.repeat(indices[..., None], 3, axis=2)
        return self.apply_digital_distortion(rgb, frame_index, activity)

    def apply_digital_distortion(
        self,
        rgb: np.ndarray,
        frame_index: int,
        activity: float = 0.0,
    ) -> np.ndarray:
        """Apply the same restrained RGB displacement to either renderer's colors."""
        result = rgb.copy()
        if self.settings.digital_distortion and self.settings.distortion_strength > 0:
            rng = np.random.default_rng(self.settings.seed ^ 0x5A17 + frame_index * 917)
            if activity > 0.12 or rng.random() < 0.10 + activity * 0.35:
                maximum = max(1, int(1 + 5 * self.settings.distortion_strength + activity * 3))
                red_shift = int(rng.integers(-maximum, maximum + 1))
                blue_shift = -red_shift
                if red_shift:
                    result[..., 0] = self._shift(result[..., 0], red_shift)
                    result[..., 2] = self._shift(result[..., 2], blue_shift)
        return np.ascontiguousarray(result, dtype=np.uint8)

    def _horizontal_glitch(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
        burst: bool,
        activity: float,
        intro_boost: float,
    ) -> np.ndarray:
        strength = self.settings.glitch_strength * intro_boost
        if not burst and rng.random() > strength * 0.22:
            return image
        result = image.copy()
        height, width = image.shape
        bands = int(rng.integers(1, 4 + int(activity * 4)))
        for _ in range(bands):
            band_height = int(rng.integers(1, max(2, height // 18 + 1)))
            y = int(rng.integers(0, max(1, height - band_height)))
            max_shift = max(1, int(width * 0.055 * strength * (1.0 + activity)))
            shift = int(rng.integers(-max_shift, max_shift + 1))
            if shift:
                result[y : y + band_height] = self._shift(image[y : y + band_height], shift)
        return result

    def _pixel_displacement(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
        burst: bool,
        intro_boost: float,
    ) -> np.ndarray:
        strength = self.settings.displacement_strength * intro_boost
        if not burst or rng.random() > min(0.9, strength * 1.5):
            return image
        result = image.copy()
        height, width = image.shape
        blocks = int(rng.integers(1, 5))
        for _ in range(blocks):
            block_width = int(rng.integers(max(2, width // 30), max(3, width // 5)))
            block_height = int(rng.integers(1, max(2, height // 20)))
            x = int(rng.integers(0, max(1, width - block_width)))
            y = int(rng.integers(0, max(1, height - block_height)))
            dx = int(rng.integers(-max(1, int(width * 0.025 * strength)), max(2, int(width * 0.025 * strength) + 1)))
            source = image[y : y + block_height, x : x + block_width]
            result[y : y + block_height, x : x + block_width] = self._shift(source, dx)
        return result

    def _digital_noise(
        self,
        image: np.ndarray,
        rng: np.random.Generator,
        burst: bool,
        intro_boost: float,
    ) -> np.ndarray:
        result = image
        height = image.shape[0]
        density = self.settings.noise_strength * 0.020 * intro_boost * (1.5 if burst else 1.0)
        mask = rng.random(image.shape, dtype=np.float32) < density
        values = rng.choice(np.array([0.0, 0.75, 1.0], dtype=np.float32), size=image.shape)
        result = np.where(mask, values, result)
        if burst:
            lines = int(rng.integers(0, 3))
            for _ in range(lines):
                y = int(rng.integers(0, height))
                result[y] *= float(rng.uniform(0.1, 0.6))
        return result

    def _get_vignette(self, shape: tuple[int, int]) -> np.ndarray:
        if self._vignette_shape != shape or self._vignette_mask is None:
            height, width = shape
            yy, xx = np.ogrid[-1.0:1.0:complex(height), -1.0:1.0:complex(width)]
            radius = np.sqrt((xx * 0.82) ** 2 + yy**2) / np.sqrt(1.0 + 0.82**2)
            edge = np.clip((radius - 0.20) / 0.80, 0.0, 1.0) ** 1.8
            self._vignette_mask = (1.0 - edge * self.settings.vignette_strength).astype(np.float32)
            self._vignette_shape = shape
        return self._vignette_mask

    @staticmethod
    def _shift(array: np.ndarray, amount: int) -> np.ndarray:
        """Horizontal shift with edge replication rather than wraparound."""
        if amount == 0:
            return array.copy()
        if array.ndim == 2:
            padding = ((0, 0), (abs(amount), abs(amount)))
        else:
            padding = ((0, 0), (abs(amount), abs(amount)), (0, 0))
        padded = np.pad(array, padding, mode="edge")
        width = array.shape[1]
        start = abs(amount) - amount
        return padded[:, start : start + width].copy()
