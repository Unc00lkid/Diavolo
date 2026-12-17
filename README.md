# DIAVOLO

**A looping, purple monochrome terminal animation.**

DIAVOLO renders the supplied Diavolo scene directly as terminal characters using Unicode Braille, half-block glyphs and ANSI True Color. It does not use Kitty Graphics Protocol or display video frames as terminal images.

## Two launch commands

After installation, run either command from any directory:

```bash
diavolo
```

Plays the scene with its original audio.

```bash
doppio
```

Plays the same scene silently.

Playback loops continuously until you press `Esc` or `Ctrl+C`.

## Features

- Terminal-only renderer: Unicode Braille and half-block characters (`▀`)
- Purple monochrome palette, CRT scanlines, grain, digital noise and glitch effects
- Original scene frame order and timing
- Continuous playback; the first frame starts again immediately after the final frame
- Original audio through FFplay (`doppio` disables it)
- Memory-mapped frame cache so the source video is decoded only when needed
- Terminal resize handling and terminal-state restoration on exit

## Requirements

- Linux
- Python 3.11+
- FFmpeg, including `ffplay`
- A terminal supporting Unicode and ANSI True Color
- A font containing Unicode Braille Patterns

On Arch Linux:

```bash
sudo pacman -S --needed python python-pip ffmpeg
```

## Get the source video

The anime footage is copyrighted material and is deliberately **not included in the public Git repository**. Provide a copy that you are legally allowed to use:

```text
assets/reference/scene.mp4
```

The file must be named exactly `scene.mp4`.

## Install on Arch Linux

Clone the repository, place `scene.mp4` in the path above, then run:

```bash
chmod +x install.sh
./install.sh
```

The installer creates a virtual environment inside the project, installs Python dependencies and creates these launchers:

- `~/.local/bin/diavolo`
- `~/.local/bin/doppio`

If `~/.local/bin` is not in your `PATH`, add this line to `~/.bashrc` (or your shell's equivalent), then open a new terminal:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

## Run from the project directory (without installing launchers)

```bash
./run.sh
./run.sh --no-audio
```

`--mode terminal` remains accepted for compatibility, but Terminal Render is the only supported renderer.

## Controls

| Key | Action |
|---|---|
| `Space` | Pause / resume |
| `R` | Restart the scene |
| `F` | Toggle fullscreen in supported Kitty terminals |
| `Esc` | Exit |

`Ctrl+C` also exits and restores the terminal.

## Configuration

Visual settings are stored in `config/config.json`. You can adjust the purple palette effects, scanlines, grain, noise, glitch intensity, dithering and terminal render dimensions.

## Uninstall launch commands

From the project directory:

```bash
./uninstall.sh
```

This removes the `diavolo` and `doppio` launchers. It does not delete the project or its virtual environment.

## Development

```bash
python -m unittest discover -s tests -v
```

The source code is MIT-licensed. The separately supplied anime video remains subject to its own copyright and is not covered by the project license.

## Автор

made by Unc00lkid -- @Unc00lkid
