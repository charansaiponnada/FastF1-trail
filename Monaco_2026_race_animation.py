"""
Monaco Grand Prix — 2D animated race replay from FastF1 telemetry
===================================================================

Run this LOCALLY (not in Colab) — see the notes at the bottom of this
file about why Colab was blocked (F1's CDN returns 403 for cloud/
datacenter IPs).

Setup (one-time):
    pip install fastf1 pandas matplotlib numpy
    # ffmpeg must be installed and on your PATH:
    #   macOS:   brew install ffmpeg
    #   Ubuntu:  sudo apt-get install ffmpeg
    #   Windows: https://ffmpeg.org/download.html  (add the bin/ folder to PATH)

Usage:
    python monaco_2026_race_animation.py
    python monaco_2026_race_animation.py --year 2025 --event Monaco --session R
    python monaco_2026_race_animation.py --output ./my_race.mp4 --downsample 5
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation

import fastf1


# ============================================================
# CLI ARGS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Render a 2D F1 race replay video from FastF1 telemetry.")
    parser.add_argument("--year", type=int, default=2026, help="Season year (default: 2026)")
    parser.add_argument("--event", type=str, default="Monaco", help="Event name, e.g. 'Monaco' (default: Monaco)")
    parser.add_argument("--session", type=str, default="R", help="Session identifier: FP1/FP2/FP3/Q/S/R (default: R)")
    parser.add_argument("--cache-dir", type=str, default="./f1_cache", help="Local FastF1 cache directory")
    parser.add_argument("--output", type=str, default="./race_animation.mp4", help="Output video path")
    parser.add_argument("--downsample", type=int, default=10, help="Keep every Nth telemetry sample (default: 10)")
    parser.add_argument("--fps", type=int, default=20, help="Output video frame rate (default: 20)")
    return parser.parse_args()


# ============================================================
# DATA LOADING
# ============================================================

def load_session(year, event, session_id, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)

    print(f"Loading {year} {event} Grand Prix — session '{session_id}' ...")
    session = fastf1.get_session(year, event, session_id)
    session.load(telemetry=True, laps=True, weather=False, messages=False)

    print("Session loaded.")
    print(f"Drivers: {len(session.drivers)}")

    if not session.pos_data or all(df.empty for df in session.pos_data.values()):
        raise RuntimeError(
            "FastF1 loaded the session object but returned NO position/car telemetry.\n"
            "This is a data-availability problem on FastF1's/F1's end for this specific\n"
            "request, not a bug in this script. Things to try:\n"
            "  1) pip install --upgrade fastf1\n"
            "  2) delete the cache dir and retry fresh\n"
            "  3) try a different, definitely-archived session (e.g. --year 2024)\n"
            "  4) check https://github.com/theOehrly/Fast-F1/issues for open reports\n"
        )

    return session


# ============================================================
# TELEMETRY EXTRACTION
# ============================================================

def extract_telemetry(session, downsample):
    driver_meta = {}
    for driver in session.drivers:
        try:
            color = fastf1.plotting.get_driver_color(driver, session=session)
        except Exception:
            color = "#FFFFFF"
        driver_meta[driver] = {"color": color}

    telemetry_data = {}
    for driver in session.drivers:
        pos = session.pos_data.get(driver)
        if pos is None or pos.empty:
            print(f"Skipping {driver}: no position data")
            continue

        tel = pos.copy()
        tel["AbsoluteSeconds"] = tel["Time"].dt.total_seconds()
        tel = tel.iloc[::downsample].copy()

        telemetry_data[driver] = tel
        print(f"{driver}: {len(tel):,} telemetry points")

    if not telemetry_data:
        raise RuntimeError("No usable telemetry for any driver — cannot build the animation.")

    return driver_meta, telemetry_data


def build_time_axis(telemetry_data):
    all_times = np.concatenate(
        [t["AbsoluteSeconds"].dropna().values for t in telemetry_data.values()]
    )
    time_steps = np.unique(all_times)
    time_steps.sort()
    print(f"Animation frames: {len(time_steps):,}")
    return time_steps


# ============================================================
# RENDERING
# ============================================================

def render_animation(driver_meta, telemetry_data, time_steps, output_path, fps):
    reference_driver = next(iter(telemetry_data))
    track = telemetry_data[reference_driver]

    fig, ax = plt.subplots(figsize=(10, 10), facecolor="#111111")
    ax.set_facecolor("#111111")

    ax.plot(track["X"], track["Y"], color="#333333", linewidth=4, zorder=1)

    dots = {}
    for driver, meta in driver_meta.items():
        if driver not in telemetry_data:
            continue
        dot, = ax.plot([], [], "o", color=meta["color"], markersize=7, label=driver, zorder=3)
        dots[driver] = dot

    padding = 500
    ax.set_xlim(track["X"].min() - padding, track["X"].max() + padding)
    ax.set_ylim(track["Y"].min() - padding, track["Y"].max() + padding)
    ax.set_aspect("equal")
    ax.axis("off")

    def update(frame):
        current_sec = time_steps[frame]
        artists = []

        for driver, tel in telemetry_data.items():
            if driver not in dots:
                continue

            valid = tel[tel["AbsoluteSeconds"] <= current_sec]
            if valid.empty:
                dots[driver].set_data([], [])
                continue

            row = valid.iloc[-1]
            if pd.isna(row["X"]) or pd.isna(row["Y"]):
                dots[driver].set_data([], [])
                continue

            dots[driver].set_data([row["X"]], [row["Y"]])
            artists.append(dots[driver])

        return artists

    print("Rendering animation...")
    ani = animation.FuncAnimation(
        fig, update, frames=len(time_steps), interval=50, blit=True
    )

    writer = animation.FFMpegWriter(
        fps=fps,
        metadata={"artist": "FastF1 Render Engine", "title": "F1 Race Replay"},
        bitrate=1800,
    )

    ani.save(output_path, writer=writer)
    plt.close(fig)

    print(f"Success! Video saved to:\n{output_path}")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    try:
        session = load_session(args.year, args.event, args.session, args.cache_dir)
    except RuntimeError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    driver_meta, telemetry_data = extract_telemetry(session, args.downsample)
    time_steps = build_time_axis(telemetry_data)
    render_animation(driver_meta, telemetry_data, time_steps, args.output, args.fps)


if __name__ == "__main__":
    main()


# ============================================================
# WHY THIS FAILED IN COLAB (context, not code)
# ============================================================
#
# Requests to livetiming.formula1.com returned 403 "Request blocked" from
# CloudFront for every session tested (both 2025 and 2026), with the exact
# same failure signature reported by other users on cloud/datacenter IPs
# (see github.com/theOehrly/Fast-F1/issues/688). This points to F1's CDN
# blocking Google Cloud IP ranges (which Colab runs on), not a code or
# data-availability problem. Running from a normal home/office connection
# should resolve it — if it still 403s locally, the FastF1 cache from a
# working run can be zipped up and reused elsewhere without needing network
# access again for that session.