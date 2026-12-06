from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

from .settings import AppSettings
from .terminal import TerminalSession
from .terminal_renderer import TerminalRenderer
from .video_processor import SceneCache


class AudioPlayer:
    """Best-effort original AAC playback through ffplay; video never depends on it."""

    def __init__(self, source: Path, enabled: bool):
        self.source = source
        self.enabled = enabled and shutil.which("ffplay") is not None
        self._process: subprocess.Popen[bytes] | None = None

    def play(self, position: float) -> None:
        self.stop()
        if not self.enabled:
            return
        executable = shutil.which("ffplay")
        if not executable:
            return
        try:
            self._process = subprocess.Popen(
                [
                    executable,
                    "-nodisp",
                    "-autoexit",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{max(0.0, position):.6f}",
                    "-i",
                    str(self.source),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        except OSError:
            self._process = None

    def stop(self) -> None:
        process = self._process
        self._process = None
        if process is None or process.poll() is not None:
            return
        try:
            process.terminate()
            process.wait(timeout=0.25)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=0.25)
        except OSError:
            pass

    def close(self) -> None:
        self.stop()


class Player:
    def __init__(
        self,
        terminal: TerminalSession,
        settings: AppSettings,
        scene: SceneCache,
        audio_enabled: bool,
    ):
        self.terminal = terminal
        self.settings = settings
        self.scene = scene
        self.audio = AudioPlayer(settings.scene_path, audio_enabled)
        self.running = True
        self.paused = False
        self.finished = False
        self.position = 0.0
        self.current_index = 0
        self.rendered_frames = 0
        self.dropped_frames = 0
        self._started_at = time.monotonic()
        self._last_rendered_index = -1
        self._previous_source: np.ndarray | None = None
        metadata = self.scene.metadata
        self.renderer = TerminalRenderer(
            self.terminal, self.settings, metadata.width, metadata.height
        )
        self.renderer.resize()
        self.audio.play(0.0)

    def run(self) -> None:
        metadata = self.scene.metadata
        try:
            while self.running and not self.terminal.interrupted:
                self._handle_keys()
                if not self.running:
                    break
                if self.terminal.consume_resize():
                    self.renderer.resize()
                    self._last_rendered_index = -1
                    if self.paused or self.finished:
                        self._render(self.current_index)

                if not self.paused and not self.finished:
                    self.position = min(metadata.duration, time.monotonic() - self._started_at)
                    index = min(metadata.frame_count - 1, int(self.position * metadata.fps))
                    if index != self._last_rendered_index:
                        if self._last_rendered_index >= 0 and index > self._last_rendered_index + 1:
                            self.dropped_frames += index - self._last_rendered_index - 1
                        self._render(index)
                    if self.position >= metadata.duration:
                        # Continuous playback: immediately restart at frame zero.
                        self.restart()
                    else:
                        next_frame_at = self._started_at + (index + 1) / metadata.fps
                        time.sleep(max(0.001, min(0.008, next_frame_at - time.monotonic())))
                else:
                    time.sleep(0.012)
        finally:
            self.close()

    def _render(self, index: int) -> None:
        source = self.scene.frame(index)
        activity = 0.0
        if self._previous_source is not None and source.shape == self._previous_source.shape:
            activity = float(cv2.mean(cv2.absdiff(source, self._previous_source))[0]) / 255.0
        self.renderer.render(source, index, activity, fps=self.scene.metadata.fps)
        self._previous_source = source
        self.current_index = index
        self._last_rendered_index = index
        self.rendered_frames += 1

    def _handle_keys(self) -> None:
        for key in self.terminal.read_keys():
            if key == "esc":
                self.running = False
            elif key == "space":
                self.toggle_pause()
            elif key == "r":
                self.restart()

    def toggle_pause(self) -> None:
        if self.finished:
            self.restart()
            return
        if self.paused:
            self.paused = False
            self._started_at = time.monotonic() - self.position
            self.audio.play(self.position)
        else:
            self.position = min(
                self.scene.metadata.duration,
                time.monotonic() - self._started_at,
            )
            self.paused = True
            self.audio.stop()

    def restart(self) -> None:
        self.position = 0.0
        self.current_index = 0
        self.paused = False
        self.finished = False
        self._started_at = time.monotonic()
        self._last_rendered_index = -1
        self._previous_source = None
        self.audio.play(0.0)

    def close(self) -> None:
        self.audio.close()
        self.renderer.close()
