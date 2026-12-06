from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, TypeVar

from .utils import project_root, resolve_path


@dataclass(slots=True)
class VideoSettings:
    scene_path: str = "assets/reference/scene.mp4"
    cache_dir: str = "assets/cache/scene"
    default_mode: str = "terminal"
    audio: bool = True
    loop: bool = True


@dataclass(slots=True)
class RenderSettings:
    terminal_max_cols: int = 180
    terminal_braille_bias: float = 0.58
    horizontal_margin: int = 1
    vertical_margin: int = 1
    fallback_cell_width: int = 10
    fallback_cell_height: int = 20


@dataclass(slots=True)
class IntroSettings:
    enabled: bool = True
    black_frames: int = 5
    duration: float = 1.6
    initial_blur: float = 5.0
    glitch_boost: float = 2.2


@dataclass(slots=True)
class EffectSettings:
    scanlines: bool = True
    scanline_strength: float = 0.16
    film_grain: bool = True
    grain_strength: float = 0.035
    digital_noise: bool = True
    noise_strength: float = 0.018
    horizontal_glitch: bool = True
    glitch_strength: float = 0.28
    pixel_displacement: bool = True
    displacement_strength: float = 0.16
    brightness_flicker: bool = True
    flicker_strength: float = 0.025
    vignette: bool = True
    vignette_strength: float = 0.32
    dithering: bool = True
    dithering_strength: float = 0.5
    purple_monochrome: bool = True
    digital_distortion: bool = True
    distortion_strength: float = 0.22
    contrast: float = 1.12
    brightness: float = 1.08
    seed: int = 1337


@dataclass(slots=True)
class AppSettings:
    video: VideoSettings
    render: RenderSettings
    intro: IntroSettings
    effects: EffectSettings
    root: Path

    @property
    def scene_path(self) -> Path:
        # Accommodate the original layout as well as assets/reference without hiding
        # a genuinely missing source file.
        configured = resolve_path(self.video.scene_path, self.root)
        if configured.exists():
            return configured
        fallback = self.root / Path(self.video.scene_path).name
        if fallback.exists():
            return fallback
        return configured

    @property
    def cache_dir(self) -> Path:
        return resolve_path(self.video.cache_dir, self.root)


T = TypeVar("T")


def _update_dataclass(instance: T, values: dict[str, Any], section: str) -> T:
    known = {field.name: field for field in fields(instance)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"Unknown option(s) in {section}: {', '.join(sorted(unknown))}")
    for name, value in values.items():
        current = getattr(instance, name)
        if isinstance(current, bool) and not isinstance(value, bool):
            raise TypeError(f"{section}.{name} must be a boolean")
        if isinstance(current, int) and not isinstance(current, bool):
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{section}.{name} must be an integer")
        elif isinstance(current, float):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise TypeError(f"{section}.{name} must be a number")
            value = float(value)
        elif isinstance(current, str) and not isinstance(value, str):
            raise TypeError(f"{section}.{name} must be a string")
        setattr(instance, name, value)
    return instance


def _validate(settings: AppSettings) -> None:
    if settings.video.default_mode != "terminal":
        raise ValueError("video.default_mode must be 'terminal'")
    for name in ("terminal_max_cols", "fallback_cell_width", "fallback_cell_height"):
        if getattr(settings.render, name) < 2:
            raise ValueError(f"render.{name} must be at least 2")
    if not 0.0 <= settings.render.terminal_braille_bias <= 1.0:
        raise ValueError("render.terminal_braille_bias must be between 0 and 1")
    if settings.intro.duration < 0 or settings.intro.black_frames < 0:
        raise ValueError("Intro duration and black_frames cannot be negative")
    for field in fields(settings.effects):
        value = getattr(settings.effects, field.name)
        if field.name.endswith("_strength") and not 0.0 <= value <= 1.0:
            raise ValueError(f"effects.{field.name} must be between 0 and 1")
    if not 0.1 <= settings.effects.contrast <= 4.0:
        raise ValueError("effects.contrast must be between 0.1 and 4")
    if not 0.0 <= settings.effects.brightness <= 3.0:
        raise ValueError("effects.brightness must be between 0 and 3")


def load_settings(config_path: str | Path | None = None) -> AppSettings:
    root = project_root()
    path = resolve_path(config_path or "config/config.json", root)
    values: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as handle:
            values = json.load(handle)
        if not isinstance(values, dict):
            raise TypeError("The configuration root must be a JSON object")
    settings = AppSettings(VideoSettings(), RenderSettings(), IntroSettings(), EffectSettings(), root)
    for section in ("video", "render", "intro", "effects"):
        supplied = values.get(section, {})
        if not isinstance(supplied, dict):
            raise TypeError(f"{section} must be a JSON object")
        _update_dataclass(getattr(settings, section), supplied, section)
    unknown_sections = set(values) - {"video", "render", "intro", "effects"}
    if unknown_sections:
        raise ValueError(f"Unknown configuration section(s): {', '.join(sorted(unknown_sections))}")
    _validate(settings)
    return settings
