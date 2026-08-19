"""
Race Replay — standalone desktop app (no browser, no server)

Loads FastF1 telemetry, builds the broadcast-style HUD in memory, and opens
it in a native window. Closing the window ends the program.

Setup:
    pip install fastf1 pandas numpy PySide6

Usage:
    python race_viewer.py
    python race_viewer.py --year 2025 --event Monaco --session R
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

import fastf1


# ============================================================
# CLI
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(description="Open a live-style race replay window from FastF1 data.")
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--event", type=str, default="Monaco")
    p.add_argument("--session", type=str, default="R")
    p.add_argument("--cache-dir", type=str, default="./f1_cache")
    p.add_argument("--downsample", type=int, default=10, help="Keep every Nth telemetry sample")
    return p.parse_args()


# ============================================================
# DATA LOADING
# ============================================================

def load_session(year, event, session_id, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    fastf1.Cache.enable_cache(cache_dir)

    print(f"Loading {year} {event} — session '{session_id}' ...")
    session = fastf1.get_session(year, event, session_id)
    session.load(telemetry=True, laps=True, weather=False, messages=False)
    print(f"Session loaded. Drivers: {len(session.drivers)}")

    if not session.pos_data or all(df.empty for df in session.pos_data.values()):
        raise RuntimeError("No position telemetry returned for this session.")

    return session


def driver_meta(session, driver):
    try:
        info = session.get_driver(driver)
        abbr = info.get("Abbreviation", driver)
        team = info.get("TeamName", "")
        color = str(info.get("TeamColor", "FFFFFF"))
        color = color if color.startswith("#") else "#" + color
    except Exception:
        abbr, team, color = driver, "", "#FFFFFF"
    return {"abbr": abbr, "team": team, "color": color}


def align_series(tel, time_steps):
    """Resample X, Y and cumulative distance-traveled onto the shared time grid."""
    t_arr = tel["AbsoluteSeconds"].to_numpy()
    x_arr = tel["X"].to_numpy()
    y_arr = tel["Y"].to_numpy()

    dx = np.diff(x_arr, prepend=x_arr[0])
    dy = np.diff(y_arr, prepend=y_arr[0])
    step_dist = np.sqrt(dx ** 2 + dy ** 2)
    step_dist[np.isnan(step_dist)] = 0
    step_dist[step_dist > 200] = 0  # ignore signal-dropout jumps (pit garage etc.)
    cum_dist = np.cumsum(step_dist)

    xs, ys, ds = [], [], []
    idx, n = 0, len(t_arr)
    last_x = last_y = last_d = None

    for t in time_steps:
        while idx < n and t_arr[idx] <= t:
            last_x, last_y, last_d = x_arr[idx], y_arr[idx], cum_dist[idx]
            idx += 1
        xs.append(None if last_x is None or pd.isna(last_x) else round(float(last_x), 1))
        ys.append(None if last_y is None or pd.isna(last_y) else round(float(last_y), 1))
        ds.append(None if last_d is None else round(float(last_d), 1))

    return xs, ys, ds


def align_lap_info(session, driver, time_steps):
    """Tire compound + current lap number, straight from FastF1's own timing feed (not Ergast)."""
    laps = session.laps.pick_driver(driver).sort_values("LapNumber")
    if laps.empty:
        return [None] * len(time_steps), [None] * len(time_steps)

    lap_end_t = laps["Time"].dt.total_seconds().to_numpy()
    compounds = laps["Compound"].to_numpy()
    lap_numbers = laps["LapNumber"].to_numpy()

    comp_arr, lap_arr = [], []
    idx, n = 0, len(lap_end_t)
    cur_comp = cur_lap = None

    for t in time_steps:
        while idx < n and lap_end_t[idx] <= t:
            cur_comp, cur_lap = compounds[idx], lap_numbers[idx]
            idx += 1
        comp_arr.append(cur_comp if isinstance(cur_comp, str) else None)
        lap_arr.append(None if cur_lap is None or pd.isna(cur_lap) else int(cur_lap))

    return comp_arr, lap_arr


def clean_track_outline(session, reference_driver, full_pos):
    """One clean lap of X/Y, so the outline doesn't draw chords across pit/garage gaps."""
    laps = session.laps.pick_driver(reference_driver)
    laps = laps[laps["LapTime"].notna()]

    if not laps.empty:
        lap = laps.pick_fastest()
        start = lap["LapStartTime"].total_seconds() if pd.notna(lap["LapStartTime"]) else None
        end = lap["Time"].total_seconds()
        if start is not None:
            window = full_pos[(full_pos["AbsoluteSeconds"] >= start) & (full_pos["AbsoluteSeconds"] <= end)]
            if len(window) > 10:
                return window["X"].round(1).tolist(), window["Y"].round(1).tolist()

    # fallback: full trace (rare — only if lap timing is unavailable)
    return full_pos["X"].round(1).tolist(), full_pos["Y"].round(1).tolist()


def build_race_data(session, downsample):
    telemetry_full = {}
    telemetry_ds = {}

    for driver in session.drivers:
        pos = session.pos_data.get(driver)
        if pos is None or pos.empty:
            print(f"Skipping {driver}: no position data")
            continue
        tel = pos.copy()
        tel["AbsoluteSeconds"] = tel["Time"].dt.total_seconds()
        telemetry_full[driver] = tel
        telemetry_ds[driver] = tel.iloc[::downsample].copy()
        print(f"{driver}: {len(telemetry_ds[driver]):,} points")

    if not telemetry_ds:
        raise RuntimeError("No usable telemetry for any driver.")

    all_times = np.concatenate([t["AbsoluteSeconds"].dropna().to_numpy() for t in telemetry_ds.values()])
    time_steps = np.unique(all_times)
    time_steps.sort()
    time_steps = [round(float(t), 1) for t in time_steps]
    print(f"Frames: {len(time_steps):,}")

    reference_driver = next(iter(telemetry_full))
    track_x, track_y = clean_track_outline(session, reference_driver, telemetry_full[reference_driver])

    drivers_out, series_out = {}, {}
    for driver, tel in telemetry_ds.items():
        drivers_out[driver] = driver_meta(session, driver)
        xs, ys, ds = align_series(tel, time_steps)
        comp_arr, lap_arr = align_lap_info(session, driver, time_steps)
        series_out[driver] = {"x": xs, "y": ys, "dist": ds, "compound": comp_arr, "lap": lap_arr}

    total_laps = None
    try:
        total_laps = int(session.laps["LapNumber"].max())
    except Exception:
        pass

    return {
        "meta": {
            "year": session.event.year if hasattr(session, "event") else None,
            "event": session.event["EventName"] if hasattr(session, "event") else "",
            "session": session.name,
            "totalLaps": total_laps,
        },
        "drivers": drivers_out,
        "track": {"x": track_x, "y": track_y},
        "timeSteps": time_steps,
        "series": series_out,
    }


# ============================================================
# HTML (data embedded directly — no fetch, no server, no CORS)
# ============================================================

HTML_TEMPLATE = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  :root {
    --bg: #0a0b0d; --panel: #16181c; --panel-border: #26292f; --red: #e10600;
    --text: #f5f5f7; --muted: #878b93; --track: #3a3d44;
    --soft: #ff2d2d; --medium: #ffd12e; --hard: #f5f5f7; --inter: #3ba838; --wet: #1e6fd9;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; height: 100%; background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Titillium Web", sans-serif; overflow: hidden; }
  #stage { position: relative; width: 100vw; height: 100vh; }
  canvas#track { position: absolute; inset: 0; width: 100%; height: 100%; }
  .hud { position: absolute; z-index: 5; }
  #eventHud { top: 20px; left: 20px; display: flex; align-items: center; gap: 12px; }
  .event-badge { background: var(--red); padding: 6px 12px; font-weight: 900; font-size: 13px;
    letter-spacing: 0.08em; text-transform: uppercase; }
  .event-name { font-weight: 700; font-size: 15px; letter-spacing: 0.03em; text-transform: uppercase; }
  .lap-counter { background: var(--panel); border: 1px solid var(--panel-border); padding: 6px 12px;
    font-family: "Consolas", monospace; font-size: 13px; color: var(--muted); }
  .lap-counter b { color: var(--text); }
  #tower { top: 20px; right: 20px; width: 190px; background: rgba(22,24,28,0.9);
    border: 1px solid var(--panel-border); max-height: 72vh; overflow-y: auto; }
  .tower-header { padding: 8px 10px; font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase;
    color: var(--muted); border-bottom: 1px solid var(--panel-border); }
  .row { display: flex; align-items: center; gap: 8px; padding: 6px 10px;
    border-bottom: 1px solid rgba(255,255,255,0.04); }
  .pos { width: 18px; font-family: "Consolas", monospace; font-weight: 700; font-size: 13px;
    color: var(--muted); text-align: right; }
  .swatch { width: 4px; height: 18px; border-radius: 1px; flex-shrink: 0; }
  .abbr { font-weight: 700; font-size: 13px; letter-spacing: 0.03em; flex: 1; }
  .tyre { width: 16px; height: 16px; border-radius: 50%; display: flex; align-items: center;
    justify-content: center; font-family: "Consolas", monospace; font-size: 9px; font-weight: 700;
    color: #0a0b0d; flex-shrink: 0; }
  #transport { left: 50%; bottom: 20px; transform: translateX(-50%); display: flex; align-items: center;
    gap: 14px; background: rgba(22,24,28,0.92); border: 1px solid var(--panel-border); padding: 10px 16px; }
  button.transport-btn { background: none; border: none; color: var(--text); font-size: 18px;
    cursor: pointer; width: 30px; }
  .speed-group { display: flex; gap: 4px; }
  .speed-btn { background: var(--panel); border: 1px solid var(--panel-border); color: var(--muted);
    font-family: "Consolas", monospace; font-size: 11px; padding: 4px 8px; cursor: pointer; }
  .speed-btn.active { color: var(--text); border-color: var(--red); background: rgba(225,6,0,0.15); }
  input[type="range"] { width: 320px; accent-color: var(--red); }
  .time-readout { font-family: "Consolas", monospace; font-size: 12px; color: var(--muted); min-width: 90px; }
</style>
</head>
<body>
<div id="stage">
  <canvas id="track"></canvas>
  <div class="hud" id="eventHud">
    <div class="event-badge">REPLAY</div>
    <div class="event-name" id="eventName">—</div>
    <div class="lap-counter">LAP <b id="lapNum">-</b>/<span id="lapTotal">-</span></div>
  </div>
  <div class="hud" id="tower">
    <div class="tower-header">Timing (by distance)</div>
    <div id="towerRows"></div>
  </div>
  <div class="hud" id="transport">
    <button class="transport-btn" id="playBtn">⏸</button>
    <input type="range" id="scrubber" min="0" max="0" value="0" step="1" />
    <div class="time-readout" id="timeReadout">00:00 / 00:00</div>
    <div class="speed-group" id="speedGroup"></div>
  </div>
</div>

<script>
const data = __RACE_DATA__;

(function () {
  const stage = document.getElementById("stage");
  const canvas = document.getElementById("track");
  const ctx = canvas.getContext("2d");
  const towerRows = document.getElementById("towerRows");
  const eventNameEl = document.getElementById("eventName");
  const lapNumEl = document.getElementById("lapNum");
  const lapTotalEl = document.getElementById("lapTotal");
  const playBtn = document.getElementById("playBtn");
  const scrubber = document.getElementById("scrubber");
  const timeReadout = document.getElementById("timeReadout");
  const speedGroup = document.getElementById("speedGroup");

  const TYRE_COLORS = { SOFT: "var(--soft)", MEDIUM: "var(--medium)", HARD: "var(--hard)", INTERMEDIATE: "var(--inter)", WET: "var(--wet)" };
  const TYRE_LETTER = { SOFT: "S", MEDIUM: "M", HARD: "H", INTERMEDIATE: "I", WET: "W" };

  const driverIds = Object.keys(data.series);
  const nFrames = data.timeSteps.length;
  const maxTime = data.timeSteps[nFrames - 1];

  eventNameEl.textContent = `${data.meta.year} ${data.meta.event} — ${data.meta.session}`;
  lapTotalEl.textContent = data.meta.totalLaps ?? "-";

  function resize() {
    canvas.width = stage.clientWidth * devicePixelRatio;
    canvas.height = stage.clientHeight * devicePixelRatio;
    canvas.style.width = stage.clientWidth + "px";
    canvas.style.height = stage.clientHeight + "px";
  }
  resize();
  window.addEventListener("resize", resize);

  const xs = data.track.x, ys = data.track.y;
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(...ys), maxY = Math.max(...ys);
  const trackW = maxX - minX, trackH = maxY - minY;

  function project(x, y) {
    const pad = 90 * devicePixelRatio;
    const availW = canvas.width - pad * 2;
    const availH = canvas.height - pad * 2;
    const scale = Math.min(availW / trackW, availH / trackH);
    const px = pad + (x - minX) * scale + (availW - trackW * scale) / 2;
    const py = canvas.height - (pad + (y - minY) * scale + (availH - trackH * scale) / 2);
    return [px, py];
  }

  let simTime = 0, playing = true, speed = 50, lastTs = null;
  const speeds = [10, 25, 50, 100, 200];
  speeds.forEach(s => {
    const btn = document.createElement("button");
    btn.className = "speed-btn" + (s === speed ? " active" : "");
    btn.textContent = s + "x";
    btn.onclick = () => {
      speed = s;
      [...speedGroup.children].forEach(c => c.classList.remove("active"));
      btn.classList.add("active");
    };
    speedGroup.appendChild(btn);
  });

  scrubber.max = nFrames - 1;

  function fmt(t) {
    const m = Math.floor(t / 60).toString().padStart(2, "0");
    const s = Math.floor(t % 60).toString().padStart(2, "0");
    return `${m}:${s}`;
  }

  function findFrameIndex(t) {
    let lo = 0, hi = nFrames - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (data.timeSteps[mid] < t) lo = mid + 1; else hi = mid;
    }
    return lo;
  }

  playBtn.onclick = () => { playing = !playing; playBtn.textContent = playing ? "⏸" : "▶"; };
  window.addEventListener("keydown", e => { if (e.code === "Space") { e.preventDefault(); playBtn.onclick(); } });
  scrubber.addEventListener("input", () => {
    playing = false; playBtn.textContent = "▶";
    simTime = data.timeSteps[+scrubber.value];
  });

  function draw(frameIdx) {
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.beginPath();
    for (let i = 0; i < xs.length; i++) {
      const [px, py] = project(xs[i], ys[i]);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue("--track");
    ctx.lineWidth = 5 * devicePixelRatio;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.stroke();

    const board = [];
    driverIds.forEach(id => {
      const s = data.series[id];
      const x = s.x[frameIdx], y = s.y[frameIdx];
      const meta = data.drivers[id];

      if (x !== null && y !== null) {
        const [px, py] = project(x, y);
        ctx.beginPath();
        ctx.arc(px, py, 6 * devicePixelRatio, 0, Math.PI * 2);
        ctx.fillStyle = meta.color;
        ctx.fill();
        ctx.lineWidth = 1.5 * devicePixelRatio;
        ctx.strokeStyle = "#0a0b0d";
        ctx.stroke();

        ctx.font = `700 ${11 * devicePixelRatio}px sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = "#f5f5f7";
        ctx.fillText(meta.abbr, px, py - 12 * devicePixelRatio);
      }

      board.push({ id, abbr: meta.abbr, color: meta.color, dist: s.dist[frameIdx], compound: s.compound[frameIdx], lap: s.lap[frameIdx] });
    });

    board.sort((a, b) => {
      if (a.dist === null) return 1;
      if (b.dist === null) return -1;
      return b.dist - a.dist;
    });

    towerRows.innerHTML = "";
    let leaderLap = null;
    board.forEach((d, i) => {
      if (i === 0 && d.lap !== null) leaderLap = d.lap;
      const row = document.createElement("div");
      row.className = "row";
      const tyreBg = d.compound && TYRE_COLORS[d.compound] ? TYRE_COLORS[d.compound] : "#3a3d43";
      const tyreLetter = d.compound && TYRE_LETTER[d.compound] ? TYRE_LETTER[d.compound] : "–";
      row.innerHTML = `
        <div class="pos">${i + 1}</div>
        <div class="swatch" style="background:${d.color}"></div>
        <div class="abbr">${d.abbr}</div>
        <div class="tyre" style="background:${tyreBg}">${tyreLetter}</div>
      `;
      towerRows.appendChild(row);
    });

    lapNumEl.textContent = leaderLap ?? "-";
    scrubber.value = frameIdx;
    timeReadout.textContent = `${fmt(simTime)} / ${fmt(maxTime)}`;
  }

  function tick(ts) {
    if (lastTs === null) lastTs = ts;
    const dt = (ts - lastTs) / 1000;
    lastTs = ts;
    if (playing) {
      simTime += dt * speed;
      if (simTime >= maxTime) { simTime = maxTime; playing = false; playBtn.textContent = "▶"; }
    }
    draw(findFrameIndex(simTime));
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
</script>
</body>
</html>
"""


def build_html(race_data):
    return HTML_TEMPLATE.replace("__RACE_DATA__", json.dumps(race_data))


# ============================================================
# APP WINDOW
# ============================================================

def launch_window(html, title):
    try:
        from PySide6.QtWidgets import QApplication, QMainWindow
        from PySide6.QtWebEngineWidgets import QWebEngineView
        from PySide6.QtCore import QUrl
    except ImportError:
        print(
            "\nPySide6 isn't installed. Run:\n    pip install PySide6\n",
            file=sys.stderr,
        )
        sys.exit(1)

    class RaceWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(title)
            self.resize(1280, 800)
            self.view = QWebEngineView()
            self.view.setHtml(html, baseUrl=QUrl("about:blank"))
            self.setCentralWidget(self.view)

    app = QApplication(sys.argv)
    win = RaceWindow()
    win.show()
    sys.exit(app.exec())


def main():
    args = parse_args()

    try:
        session = load_session(args.year, args.event, args.session, args.cache_dir)
        race_data = build_race_data(session, args.downsample)
    except RuntimeError as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)

    html = build_html(race_data)
    title = f"{race_data['meta']['year']} {race_data['meta']['event']} — {race_data['meta']['session']}"
    launch_window(html, title)


if __name__ == "__main__":
    main()