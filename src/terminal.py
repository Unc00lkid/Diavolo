from __future__ import annotations

import fcntl
import os
import select
import shutil
import signal
import struct
import sys
import termios
import tty
from dataclasses import dataclass
from types import FrameType
from typing import Self

from .settings import RenderSettings


@dataclass(frozen=True, slots=True)
class TerminalSize:
    columns: int
    rows: int
    cell_width: int
    cell_height: int


class TerminalSession:
    """Owns terminal state and guarantees restoration on every normal exit path."""

    def __init__(self, render_settings: RenderSettings):
        self.settings = render_settings
        self._saved_termios: list[object] | None = None
        self._entered = False
        self._resized = False
        self._interrupted = False
        self._old_handlers: dict[int, object] = {}

    @property
    def resized(self) -> bool:
        return self._resized

    @property
    def interrupted(self) -> bool:
        return self._interrupted

    def consume_resize(self) -> bool:
        value = self._resized
        self._resized = False
        return value

    def __enter__(self) -> Self:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            raise RuntimeError("DIAVOLO needs an interactive TTY. Use --export-dir for offline checks.")
        self._saved_termios = termios.tcgetattr(sys.stdin.fileno())
        tty.setcbreak(sys.stdin.fileno(), termios.TCSANOW)
        for signum in (signal.SIGWINCH, signal.SIGINT, signal.SIGTERM):
            self._old_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, self._on_signal)
        self._entered = True
        self.write("\x1b[?1049h\x1b[?25l\x1b[0m\x1b[48;2;0;0;0m\x1b[2J\x1b[H")
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._entered:
            try:
                self.write("\x1b[?2026l\x1b[0m\x1b[?25h\x1b[?1049l")
            except OSError:
                pass
            self._entered = False
        if self._saved_termios is not None:
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self._saved_termios)
            self._saved_termios = None
        for signum, handler in self._old_handlers.items():
            signal.signal(signum, handler)
        self._old_handlers.clear()

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        if signum == signal.SIGWINCH:
            self._resized = True
        else:
            self._interrupted = True

    def size(self) -> TerminalSize:
        size = shutil.get_terminal_size(fallback=(100, 32))
        cell_width, cell_height = self._ioctl_cell_size()
        return TerminalSize(
            max(8, size.columns),
            max(4, size.lines),
            cell_width or self.settings.fallback_cell_width,
            cell_height or self.settings.fallback_cell_height,
        )

    @staticmethod
    def _ioctl_cell_size() -> tuple[int, int]:
        try:
            packed = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\0" * 8)
            _rows, _columns, pixel_width, pixel_height = struct.unpack("HHHH", packed)
            if pixel_width and pixel_height and _columns and _rows:
                return max(1, pixel_width // _columns), max(1, pixel_height // _rows)
        except OSError:
            pass
        return 0, 0

    def read_keys(self) -> list[str]:
        keys: list[str] = []
        try:
            while select.select([sys.stdin], [], [], 0)[0]:
                data = os.read(sys.stdin.fileno(), 4096).decode("utf-8", errors="ignore")
                if not data:
                    break
                for char in data:
                    if char == "\x1b":
                        keys.append("esc")
                    elif char in (" ", "\r", "\n"):
                        keys.append("space")
                    elif char.lower() in {"1", "2", "r", "f"}:
                        keys.append(char.lower())
        except (OSError, ValueError):
            return keys
        return keys

    def write(self, data: str | bytes) -> None:
        encoded = data.encode("utf-8") if isinstance(data, str) else data
        view = memoryview(encoded)
        while view:
            written = os.write(sys.stdout.fileno(), view)
            view = view[written:]

    def clear(self) -> None:
        self.write("\x1b[0;48;2;0;0;0m\x1b[2J\x1b[H")
