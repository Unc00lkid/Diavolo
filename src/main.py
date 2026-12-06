from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2

from . import __version__
from .effects import EffectsPipeline
from .player import Player
from .settings import AppSettings, load_settings
from .terminal import TerminalSession, TerminalSize
from .terminal_renderer import TerminalRenderer
from .utils import resolve_path
from .video_processor import SceneCache, VideoProcessor


class _OfflineTerminal:
    """Minimal terminal sink used only by the deterministic offline exporter."""

    def __init__(self, columns: int = 120, rows: int = 36):
        self._size = TerminalSize(columns, rows, 10, 20)
        self.data = ""

    def size(self) -> TerminalSize:
        return self._size

    def clear(self) -> None:
        self.data = ""

    def write(self, data: str | bytes) -> None:
        self.data += data.decode("utf-8") if isinstance(data, bytes) else data


def _cache_progress(index: int, total: int) -> None:
    if index == 1 or index % 30 == 0 or index == total:
        print(f"\rPreparing DIAVOLO cache: {index}/{total} frames", end="", flush=True)
        if index == total:
            print()


def _load_scene(settings: AppSettings, rebuild: bool) -> SceneCache:
    processor = VideoProcessor(settings)
    return processor.load_or_build(_cache_progress, force_rebuild=rebuild)


def export_frames(settings: AppSettings, scene: SceneCache, destination: Path) -> None:
    """Export real scene frames for headless visual/integration verification."""
    destination.mkdir(parents=True, exist_ok=True)
    count = scene.metadata.frame_count
    indices = sorted({min(count - 1, int(second * scene.metadata.fps)) for second in (1, 4, 8, 11, 14.7, 18.7, 21.3)})
    effects = EffectsPipeline(settings)
    sink = _OfflineTerminal()
    terminal = TerminalRenderer(sink, settings, scene.metadata.width, scene.metadata.height)  # type: ignore[arg-type]
    for index in indices:
        source = scene.frame(index)
        luma = effects.process_luma(
            source,
            (scene.metadata.width, scene.metadata.height),
            index,
            fps=scene.metadata.fps,
        )
        rgb = effects.colorize(luma, index)
        if not cv2.imwrite(str(destination / f"preview_{index:04d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
            raise RuntimeError("Could not write PNG export")
        sink.data = ""
        terminal.render(source, index, fps=scene.metadata.fps)
        ansi = sink.data
        (destination / f"terminal_{index:04d}.ansi").write_text(ansi, encoding="utf-8")
        plain = re.sub(r"\x1b\[[0-9;]*H", "\n", ansi)
        plain = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", plain).strip("\n")
        (destination / f"terminal_{index:04d}.txt").write_text(plain + "\n", encoding="utf-8")
        print(
            f"frame {index:04d}: PNG preview + ANSI/text "
            f"({terminal.last_braille_cells} Braille, {terminal.last_halfblock_cells} half-block cells)"
        )
    print(f"Exported {len(indices)} original frames to {destination}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="diavolo",
        description="Looping symbolic terminal rendering of the original Diavolo scene.",
    )
    parser.add_argument("--mode", choices=("terminal",), default="terminal", help="symbolic terminal renderer (only supported mode)")
    parser.add_argument("--config", type=Path, help="alternative JSON configuration")
    parser.add_argument("--no-audio", action="store_true", help="disable original scene audio")
    parser.add_argument("--rebuild-cache", action="store_true", help="decode and rebuild the scene cache")
    parser.add_argument(
        "--export-dir",
        type=Path,
        help="export representative real frames as PNG and ANSI without starting a TTY session",
    )
    parser.add_argument("--version", action="version", version=f"DIAVOLO {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scene: SceneCache | None = None
    try:
        settings = load_settings(args.config)
        settings.video.loop = True
        scene = _load_scene(settings, args.rebuild_cache)
        if args.export_dir:
            export_frames(settings, scene, resolve_path(args.export_dir, settings.root))
            return 0

        with TerminalSession(settings.render) as terminal:
            player = Player(
                terminal,
                settings,
                scene,
                audio_enabled=settings.video.audio and not args.no_audio,
            )
            player.run()
        return 0
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        print(f"DIAVOLO: {error}", file=sys.stderr)
        return 1
    finally:
        if scene is not None:
            scene.close()


if __name__ == "__main__":
    raise SystemExit(main())
