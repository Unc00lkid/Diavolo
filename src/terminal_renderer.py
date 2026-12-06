from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .effects import EffectsPipeline, floyd_steinberg
from .settings import AppSettings
from .terminal import TerminalSession, TerminalSize
from .utils import fit_size

# Braille dot bit positions in (y, x) order. Dots 7 and 8 occupy the bottom row.
_BRAILLE_WEIGHTS = np.array([[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]], dtype=np.uint16)
_BLACK = (0, 0, 0)


@dataclass(frozen=True, slots=True)
class TerminalLayout:
    columns: int
    rows: int
    column: int
    row: int


class TerminalRenderer:
    """ANSI True Color hybrid of 2×4 Braille cells and two-tone half-blocks."""

    def __init__(self, terminal: TerminalSession, settings: AppSettings, source_width: int, source_height: int):
        self.terminal = terminal
        self.settings = settings
        self.effects = EffectsPipeline(settings)
        self.source_width = source_width
        self.source_height = source_height
        self.layout: TerminalLayout | None = None
        self.last_braille_cells = 0
        self.last_halfblock_cells = 0

    def resize(self, size: TerminalSize | None = None) -> None:
        size = size or self.terminal.size()
        margin_x = self.settings.render.horizontal_margin
        margin_y = self.settings.render.vertical_margin
        available_columns = max(1, min(size.columns - margin_x * 2, self.settings.render.terminal_max_cols))
        available_rows = max(1, size.rows - margin_y * 2)
        pixel_width, pixel_height = fit_size(
            self.source_width,
            self.source_height,
            available_columns * size.cell_width,
            available_rows * size.cell_height,
        )
        columns = max(1, min(available_columns, pixel_width // size.cell_width))
        rows = max(1, min(available_rows, pixel_height // size.cell_height))
        # Rebalance after integer cell rounding so neither axis is stretched.
        cell_aspect = size.cell_width / size.cell_height
        target_aspect = self.source_width / self.source_height
        if columns * cell_aspect / rows > target_aspect:
            columns = max(1, int(rows * target_aspect / cell_aspect))
        else:
            rows = max(1, int(columns * cell_aspect / target_aspect))
        column = max(1, margin_x + 1 + (available_columns - columns) // 2)
        row = max(1, margin_y + 1 + (available_rows - rows) // 2)
        new_layout = TerminalLayout(columns, rows, column, row)
        if new_layout != self.layout:
            self.terminal.clear()
            self.layout = new_layout

    def render(self, source: np.ndarray, frame_index: int, activity: float = 0.0, fps: float = 30.0) -> None:
        if self.layout is None:
            self.resize()
        assert self.layout is not None
        width = self.layout.columns * 2
        height = self.layout.rows * 4
        luma = self.effects.process_luma(
            source,
            (width, height),
            frame_index,
            activity,
            ordered_dither=False,
            fps=fps,
        )
        ansi = self.render_ansi(luma, frame_index, activity)
        self.terminal.write(f"\x1b[?2026h{ansi}\x1b[?2026l")

    def render_ansi(self, luma: np.ndarray, frame_index: int = 0, activity: float = 0.0) -> str:
        """Convert a stylized 2C×4R luminance plane into a complete ANSI frame."""
        if self.layout is None:
            raise RuntimeError("Terminal renderer has no layout")
        columns = self.layout.columns
        rows = self.layout.rows
        if luma.shape != (rows * 4, columns * 2):
            raise ValueError(f"Expected luminance shape {(rows * 4, columns * 2)}, got {luma.shape}")
        luma = np.clip(luma, 0.0, 1.0).astype(np.float32, copy=False)

        cells = luma.reshape(rows, 4, columns, 2).transpose(0, 2, 1, 3)
        local_range = np.ptp(cells, axis=(2, 3))
        local_std = np.std(cells, axis=(2, 3))
        range_threshold = 0.30 - self.settings.render.terminal_braille_bias * 0.20
        prefer_braille = (local_range > range_threshold) & (local_std > 0.025)

        # Braille is two-tone, not merely white dots on black. Robust local
        # levels retain facial detail in midtones instead of turning them into
        # high-frequency black/white noise.
        ordered = np.sort(cells.reshape(rows, columns, 8), axis=2)
        braille_low = ordered[..., 1]
        braille_high = ordered[..., 6]
        span = np.maximum(braille_high - braille_low, 1e-5)
        normalized = np.clip(
            (cells - braille_low[..., None, None]) / span[..., None, None],
            0.0,
            1.0,
        )
        if self.settings.effects.dithering:
            # Each glyph is an independent tiny Floyd–Steinberg surface. All
            # cells are diffused simultaneously, retaining the exact 7/16,
            # 3/16, 5/16 and 1/16 weights without a slow Python pixel loop.
            dots = self._dither_braille_cells(normalized)
        else:
            dots = normalized >= 0.5
        codes = np.sum(dots * _BRAILLE_WEIGHTS[None, None, :, :], axis=(2, 3), dtype=np.uint16)

        # Half-blocks retain two independently dithered luminance values per cell.
        half_source = cv2.resize(luma, (columns, rows * 2), interpolation=cv2.INTER_AREA)
        if self.settings.effects.dithering:
            half_luma = floyd_steinberg(half_source, levels=16)
        else:
            half_luma = np.rint(half_source * 15.0) / 15.0
        upper = half_luma[0::2]
        lower = half_luma[1::2]

        palette = self.effects.palette
        braille_colors = palette[np.rint(braille_high * 255).astype(np.uint8)]
        braille_backgrounds = palette[np.rint(braille_low * 255).astype(np.uint8)]
        upper_colors = palette[np.rint(np.clip(upper, 0, 1) * 255).astype(np.uint8)]
        lower_colors = palette[np.rint(np.clip(lower, 0, 1) * 255).astype(np.uint8)]
        braille_colors = self.effects.apply_digital_distortion(braille_colors, frame_index, activity)
        braille_backgrounds = self.effects.apply_digital_distortion(braille_backgrounds, frame_index, activity)
        upper_colors = self.effects.apply_digital_distortion(upper_colors, frame_index, activity)
        lower_colors = self.effects.apply_digital_distortion(lower_colors, frame_index, activity)

        output: list[str] = []
        current_fg: tuple[int, int, int] | None = None
        current_bg: tuple[int, int, int] | None = None
        braille_count = 0
        half_count = 0

        def set_colors(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> None:
            nonlocal current_fg, current_bg
            if fg != current_fg:
                output.append(f"\x1b[38;2;{fg[0]};{fg[1]};{fg[2]}m")
                current_fg = fg
            if bg != current_bg:
                output.append(f"\x1b[48;2;{bg[0]};{bg[1]};{bg[2]}m")
                current_bg = bg

        for y in range(rows):
            output.append(f"\x1b[{self.layout.row + y};{self.layout.column}H")
            for x in range(columns):
                code = int(codes[y, x])
                use_braille = bool(prefer_braille[y, x]) and code != 0
                if use_braille:
                    fg = tuple(int(value) for value in braille_colors[y, x])
                    bg = tuple(int(value) for value in braille_backgrounds[y, x])
                    set_colors(fg, bg)
                    output.append(chr(0x2800 + code))
                    braille_count += 1
                    continue

                top = tuple(int(value) for value in upper_colors[y, x])
                bottom = tuple(int(value) for value in lower_colors[y, x])
                if max(top + bottom) <= 2:
                    set_colors(_BLACK, _BLACK)
                    output.append(" ")
                else:
                    set_colors(top, bottom)
                    output.append("▀")
                    half_count += 1
        output.append("\x1b[0m")
        self.last_braille_cells = braille_count
        self.last_halfblock_cells = half_count
        return "".join(output)

    @staticmethod
    def _dither_braille_cells(cells: np.ndarray) -> np.ndarray:
        """Vectorized serpentine Floyd–Steinberg for an array of 4×2 glyphs."""
        work = np.clip(cells, 0.0, 1.0).astype(np.float32, copy=True)
        output = np.empty_like(work)
        for y in range(4):
            columns = (0, 1) if y % 2 == 0 else (1, 0)
            for x in columns:
                old = work[:, :, y, x].copy()
                new = (old >= 0.5).astype(np.float32)
                output[:, :, y, x] = new
                error = old - new
                next_x = x + 1 if columns == (0, 1) else x - 1
                if 0 <= next_x < 2:
                    work[:, :, y, next_x] += error * 0.4375
                if y + 1 < 4:
                    work[:, :, y + 1, x] += error * 0.3125
                    if columns == (0, 1):
                        if x > 0:
                            work[:, :, y + 1, x - 1] += error * 0.1875
                        if x + 1 < 2:
                            work[:, :, y + 1, x + 1] += error * 0.0625
                    else:
                        if x + 1 < 2:
                            work[:, :, y + 1, x + 1] += error * 0.1875
                        if x > 0:
                            work[:, :, y + 1, x - 1] += error * 0.0625
        return output >= 0.5

    def close(self) -> None:
        # Text mode owns no graphics placements; TerminalSession restores the TTY.
        return None
