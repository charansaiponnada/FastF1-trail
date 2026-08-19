"""
Export FastF1 session data (car positions + live leaderboard + tire compound)
into a single race_data.json file for the broadcast-style replay page
(race_replay.html).

Setup:
    pip install fastf1 pandas numpy

Usage:
    python export_race_data.py
    python export_race_data.py --year 2025 --event Monaco --session R
    python export_race_data.py --downsample 5 --output ./race_data.json
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import fastf1


def parse_args():
    p = argparse.ArgumentParser(description="Export FastF1 session data to JSON for the broadcast replay page.")
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--event", type=str, default="Monaco")
    p.add_argument("--session", type=str, default="R")
    p.add_argument("--cache-dir", type=str, default="./f1_cache")
    p.add_argument("--output", type=str, default="./race_data.json")
    p.add_argument("--downsample", type=int, default=10, help="Keep every Nth telemetry sample")
    return p.parse_args()


def load_session(year, event, session_id, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)

    print(f"Loading {year} {event} — session '{session_id}' ...")
    session = fastf1.get_session(year, event, session_id)
    session.load(telemetry=True, laps=True, weather=False, messages=False)

    print(f"Session loaded. Drivers: {len(session.drivers)}")

    if not session.pos_data or all(df.empty for df in session.pos_data.values()):
        raise RuntimeError(
            "No position telemetry returned for this session (see prior debugging: "
            "this usually means the request was blocked or the cache is empty). "
            "Try a different session/year, or check network access."
        )

    return session


def driver_meta(session, driver):
    try:
        info = session.get_driver(driver)
        abbr = info.get("Abbreviation", driver)
        team = info.get("TeamName", "")
        color = info.get("TeamColor", "FFFFFF")
        color = "#" + str(color) if not str(color).startswith("#") else str(color)
    except Exception:
        abbr, team, color = driver, "", "#FFFFFF"
    return {"abbr": abbr, "team": team, "color": color}


def align_xy(tel, time_steps):
    t_arr = tel["AbsoluteSeconds"].to_numpy()
    x_arr = tel["X"].to_numpy()
    y_arr = tel["Y"].to_numpy()

    xs, ys = [], []
    idx, n = 0, len(t_arr)
    last_x = last_y = None

    for t in time_steps:
        while idx < n and t_arr[idx] <= t:
            last_x, last_y = x_arr[idx], y_arr[idx]
            idx += 1
        xs.append(None if last_x is None or pd.isna(last_x) else round(float(last_x), 1))
        ys.append(None if last_y is None or pd.isna(last_y) else round(float(last_y), 1))

    return xs, ys


def align_leaderboard(session, driver, time_steps):
    laps = session.laps.pick_driver(driver).sort_values("LapNumber")
    if laps.empty:
        return [None] * len(time_steps), [None] * len(time_steps), [None] * len(time_steps)

    lap_end_t = laps["Time"].dt.total_seconds().to_numpy()
    positions = laps["Position"].to_numpy()
    compounds = laps["Compound"].to_numpy()
    lap_numbers = laps["LapNumber"].to_numpy()

    pos_arr, comp_arr, lap_arr = [], [], []
    idx, n = 0, len(lap_end_t)
    cur_pos = cur_comp = cur_lap = None

    for t in time_steps:
        while idx < n and lap_end_t[idx] <= t:
            cur_pos = positions[idx]
            cur_comp = compounds[idx]
            cur_lap = lap_numbers[idx]
            idx += 1
        pos_arr.append(None if cur_pos is None or pd.isna(cur_pos) else int(cur_pos))
        comp_arr.append(cur_comp if isinstance(cur_comp, str) else None)
        lap_arr.append(None if cur_lap is None or pd.isna(cur_lap) else int(cur_lap))

    return pos_arr, comp_arr, lap_arr


def main():
    args = parse_args()

    try:
        session = load_session(args.year, args.event, args.session, args.cache_dir)
    except RuntimeError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    telemetry = {}
    for driver in session.drivers:
        pos = session.pos_data.get(driver)
        if pos is None or pos.empty:
            print(f"Skipping {driver}: no position data")
            continue
        tel = pos.copy()
        tel["AbsoluteSeconds"] = tel["Time"].dt.total_seconds()
        tel = tel.iloc[:: args.downsample].copy()
        telemetry[driver] = tel
        print(f"{driver}: {len(tel):,} points")

    if not telemetry:
        print("\nERROR: no usable telemetry for any driver.", file=sys.stderr)
        sys.exit(1)

    all_times = np.concatenate([t["AbsoluteSeconds"].dropna().to_numpy() for t in telemetry.values()])
    time_steps = np.unique(all_times)
    time_steps.sort()
    time_steps = [round(float(t), 1) for t in time_steps]
    print(f"Frames: {len(time_steps):,}")

    reference_driver = next(iter(telemetry))
    track_x = [round(float(v), 1) for v in telemetry[reference_driver]["X"].tolist()]
    track_y = [round(float(v), 1) for v in telemetry[reference_driver]["Y"].tolist()]

    drivers_out = {}
    series_out = {}

    for driver, tel in telemetry.items():
        drivers_out[driver] = driver_meta(session, driver)

        xs, ys = align_xy(tel, time_steps)
        pos_arr, comp_arr, lap_arr = align_leaderboard(session, driver, time_steps)

        series_out[driver] = {"x": xs, "y": ys, "pos": pos_arr, "compound": comp_arr, "lap": lap_arr}

    total_laps = None
    try:
        total_laps = int(session.laps["LapNumber"].max())
    except Exception:
        pass

    output = {
        "meta": {
            "year": args.year,
            "event": args.event,
            "session": args.session,
            "totalLaps": total_laps,
        },
        "drivers": drivers_out,
        "track": {"x": track_x, "y": track_y},
        "timeSteps": time_steps,
        "series": series_out,
    }

    with open(args.output, "w") as f:
        json.dump(output, f)

    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"\nSaved {args.output} ({size_mb:.1f} MB)")
    print("Now open race_replay.html via a local server, e.g.:")
    print("  python -m http.server 8000")
    print("  then visit http://localhost:8000/race_replay.html")


if __name__ == "__main__":
    main()