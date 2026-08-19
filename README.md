# F1 Race Replay

Small FastF1-based tools for turning Formula 1 telemetry into replayable visualizations.

## What is included

- `race_viewer.py` - native desktop replay window powered by PySide6.
- `export_race_data.py` - downloads a FastF1 session and exports browser-ready `race_data.json`.
- `race_replay.html` - browser replay with a track map, timing tower, playback controls, and speed controls.
- `Monaco_2026_race_animation.py` - renders a lightweight 2D replay to an MP4 using Matplotlib and FFmpeg.

## Demo

<video src="https://raw.githubusercontent.com/charansaiponnada/FastF1-trail/main/demo.mp4" controls muted loop width="720">
	<a href="https://raw.githubusercontent.com/charansaiponnada/FastF1-trail/main/demo.mp4">Watch the demo video</a>
</video>

FastF1 stores downloaded session data in `f1_cache/`. The cache, exported data, and rendered videos are intentionally ignored by Git; `demo.mp4` is the committed exception used above.

## Requirements

- Python 3.10 or newer
- Network access for the first FastF1 download of a session
- FFmpeg on `PATH` for MP4 rendering

Create and activate a virtual environment, then install the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install fastf1 pandas numpy matplotlib PySide6
```

On Windows, install FFmpeg separately and add its `bin` directory to `PATH` before using the animation renderer.

## Native desktop replay

Run the default 2026 Monaco race session:

```powershell
python race_viewer.py
```

Choose another archived session with command-line options:

```powershell
python race_viewer.py --year 2025 --event Monaco --session R --downsample 10
```

Useful options are `--year`, `--event`, `--session`, `--cache-dir`, and `--downsample`. Session identifiers include `FP1`, `FP2`, `FP3`, `Q`, `S`, and `R`.

## Browser replay

First export the telemetry to `race_data.json`:

```powershell
python export_race_data.py
```

Then serve the project directory locally. Opening the HTML file directly is not supported because browsers block its data request from `file://`:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000/race_replay.html> in a browser. To export a different session or output path:

```powershell
python export_race_data.py --year 2025 --event Monaco --session R --output .\race_data.json --downsample 10
```

## MP4 animation

Render the default session to `race_animation.mp4`:

```powershell
python Monaco_2026_race_animation.py
```

Customize the output, sampling rate, or frame rate:

```powershell
python Monaco_2026_race_animation.py --year 2025 --event Monaco --session R --output .\my_race.mp4 --downsample 5 --fps 20
```

## FastF1 data notes

FastF1 retrieves data from upstream F1 timing services. Some sessions, especially recent or future-dated sessions, may not have telemetry available yet, and requests from cloud or datacenter IP addresses may be blocked. If a session fails, try an older archived race, upgrade FastF1, verify network access, or reuse a populated `f1_cache/` from a successful run.