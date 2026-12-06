"""Real-time demo: HLK-LD2450 -> live "human / non-living / nothing" decision.

Same features, rules and model as train_evaluate.py (results/model.joblib).

  python live_demo.py --list-ports
  python live_demo.py --port COM3                  # live sensor (close the HLK PC tool first!)
  python live_demo.py --port COM3 --calibrate 30   # first 30 s: keep the room EMPTY -> clutter map
  python live_demo.py --replay data/raw/human_P01_walking_slowly       # fallback: replay a recording
  python live_demo.py --replay data/raw/nonhuman_ceiling_fan_speed3_4.2m --speed 3
  add --no-plot for terminal output only, --log demo_log.csv to save every decision
"""
import argparse
import collections
import csv
import glob
import os
import struct
import sys
import time

import numpy as np

import train_evaluate as T
from ld2450_convert import HEADER, TAIL, FRAME_LEN, dec

HERE = os.path.dirname(os.path.abspath(__file__))
BAUD = 256000

LABELS = {  # decision -> (text, colour)
    "human": ("HUMAN PRESENT", "#1a7f37"),
    "non_human": ("NON-LIVING MOTION", "#bc4c00"),
    "clutter_rule": ("STATIC CLUTTER (ignored)", "#6e7781"),
    "no_detection": ("NO TARGET", "#6e7781"),
    "warmup": ("warming up...", "#6e7781"),
    "calibrating": ("CALIBRATING - keep the room empty", "#0969da"),
}


# ── frame sources ────────────────────────────────────────
def decode(buf, i):
    targets = []
    for k in range(3):
        x, y, v, res = struct.unpack_from("<HHHH", buf, i + 4 + 8 * k)
        if x == y == v == res == 0:
            continue
        targets.append((dec(x), dec(y), dec(v)))
    return targets


def serial_frames(port):
    import serial
    ser = serial.Serial(port, BAUD, timeout=0.05)
    buf = bytearray()
    print(f"Connected to {port} @ {BAUD} baud")
    try:
        while True:
            buf += ser.read(512)
            while True:
                i = buf.find(HEADER)
                if i < 0:
                    del buf[:-3]
                    break
                if len(buf) < i + FRAME_LEN:
                    del buf[:i]
                    break
                if buf[i + 28:i + 30] != TAIL:
                    del buf[:i + 1]
                    continue
                yield decode(buf, i)
                del buf[:i + FRAME_LEN]
    finally:
        ser.close()


def replay_frames(folder, hz, speed):
    dats = sorted(glob.glob(os.path.join(folder, "RadarData_*.dat")))
    if not dats:
        sys.exit(f"No RadarData_*.dat in {folder}")
    data = b"".join(open(p, "rb").read() for p in dats)
    i, period, t_next = 0, 1.0 / (hz * speed), time.perf_counter()
    while True:
        i = data.find(HEADER, i)
        if i < 0 or i + FRAME_LEN > len(data):
            return
        if data[i + 28:i + 30] != TAIL:
            i += 1
            continue
        t_next += period
        delay = t_next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        yield decode(data, i)
        i += FRAME_LEN


def session_hz(folder):
    sid = os.path.basename(os.path.normpath(folder))
    meta = T.load_manifest().get(sid, {})
    return float(meta["hz"]) if meta.get("hz") else T.DEFAULT_HZ


# ── live display ─────────────────────────────────────────
class Plot:
    def __init__(self, max_range):
        import matplotlib.pyplot as plt
        self.plt = plt
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.fig.canvas.manager.set_window_title("LD2450 live demo")
        r = max_range / 1000
        a = np.radians(np.linspace(-60, 60, 50))
        self.ax.fill(np.r_[0, r * np.sin(a), 0], np.r_[0, r * np.cos(a), 0], color="#f6f8fa", ec="#d0d7de")
        for rr in range(1, int(r) + 1):
            self.ax.plot(rr * np.sin(a), rr * np.cos(a), color="#d0d7de", lw=0.6)
            self.ax.text(rr * np.sin(a[-1]) + 0.05, rr * np.cos(a[-1]), f"{rr} m", fontsize=8, color="#6e7781")
        self.ax.plot(0, 0, marker="s", color="black", ms=8)
        self.ax.text(0, -0.25, "sensor", ha="center", fontsize=9)
        self.cmap_pts = self.ax.scatter([], [], marker="x", color="#6e7781", s=50, label="clutter map")
        self.trail, = self.ax.plot([], [], color="#8c959f", lw=1)
        self.dot = self.ax.scatter([], [], s=260, zorder=5)
        self.title = self.ax.set_title("", fontsize=18, fontweight="bold")
        self.info = self.ax.text(-r * 0.95, -0.55, "", fontsize=9, family="monospace", va="top")
        self.ax.set_xlim(-r * 0.95, r * 0.95)
        self.ax.set_ylim(-0.9, r + 0.2)
        self.ax.set_aspect("equal")
        self.ax.set_xlabel("x (m)")
        self.ax.set_ylabel("y (m), distance in front of sensor")
        self.fig.tight_layout()

    def set_clutter(self, cmap):
        if len(cmap):
            self.cmap_pts.set_offsets(np.asarray(cmap) / 1000)

    def update(self, xs, ys, state, info):
        text, colour = LABELS[state]
        ok = ~np.isnan(xs)
        self.trail.set_data(xs[ok] / 1000, ys[ok] / 1000)
        if ok.any():
            self.dot.set_offsets([[xs[ok][-1] / 1000, ys[ok][-1] / 1000]])
            self.dot.set_color(colour)
        else:
            self.dot.set_offsets(np.empty((0, 2)))
        self.title.set_text(text)
        self.title.set_color(colour)
        self.info.set_text(info)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

    def alive(self):
        return self.plt.fignum_exists(self.fig.number)


# ── main loop ────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--port", help="serial port of the LD2450 USB-UART adapter, e.g. COM3")
    src.add_argument("--replay", help="a recording folder, e.g. data/raw/human_P01_walking_slowly")
    src.add_argument("--list-ports", action="store_true")
    ap.add_argument("--model", default=os.path.join(HERE, "results", "model.joblib"))
    ap.add_argument("--calibrate", type=float, default=0,
                    help="seconds of EMPTY room at start to learn this room's clutter map")
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed factor")
    ap.add_argument("--seen-model", action="store_true",
                    help="replay with the final model even though it trained on that recording")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--log", help="CSV file to save every decision")
    a = ap.parse_args()

    if a.list_ports:
        from serial.tools import list_ports
        for p in list_ports.comports():
            print(f"  {p.device:8s} {p.description}")
        return
    if not (a.port or a.replay):
        ap.error("give --port COMx or --replay <folder> (or --list-ports)")

    import joblib
    bundle = joblib.load(a.model)
    model, feats, cfg = bundle["model"], bundle["features"], bundle["config"]
    cmap = np.asarray(bundle.get("clutter_map", np.zeros((0, 2))))
    if a.replay and not a.seen_model:
        # Honest replay: retrain without the recording being replayed.
        sid = os.path.basename(os.path.normpath(a.replay))
        print(f"Training a model that has NEVER seen '{sid}' (takes ~20 s)...")
        sessions = [s for s in T.load_sessions(verbose=False) if s["session_id"] != sid]
        w = T.build_windows(sessions, cfg["max_range_mm"], cmap)
        rw = w[w["stage"] == "classify"]
        model = T.make_clf().fit(rw[feats], rw["label"])
    max_range = cfg["max_range_mm"]
    hz = session_hz(a.replay) if a.replay else cfg["hz"]
    W, S = int(round(cfg["window_sec"] * hz)), max(1, int(round(cfg["step_sec"] * hz)))
    human_idx = list(model.classes_).index("human")

    frames = serial_frames(a.port) if a.port else replay_frames(a.replay, hz, a.speed)
    plot = None if a.no_plot else Plot(max_range)
    if plot:
        plot.set_clutter(cmap)
    logf = open(a.log, "w", newline="") if a.log else None
    logw = csv.writer(logf) if logf else None
    if logw:
        logw.writerow(["t_s", "state", "p_human", "x_mm", "y_mm", "v_cms"])

    xs, ys, vs = (collections.deque([np.nan] * W, maxlen=W) for _ in range(3))
    recent = collections.deque(maxlen=cfg["smooth_n"])
    calib, calib_frames = [], int(a.calibrate * hz)
    counts = collections.Counter()
    last, prev, frozen, n = None, None, 0, 0
    state, p_h = "warmup", float("nan")
    t0 = time.perf_counter()

    print("Ctrl+C (or close the plot window) to stop.\n")
    try:
        for targets in frames:
            n += 1
            # same target selection as training: range gate, then nearest to previous
            tg = [t for t in targets if np.hypot(t[0], t[1]) <= max_range]
            if tg and last is not None and len(tg) > 1:
                tg.sort(key=lambda t: np.hypot(t[0] - last[0], t[1] - last[1]))
            x, y, v = tg[0] if tg else (np.nan, np.nan, np.nan)
            if tg:
                last = (x, y)
                still = (prev is not None and abs(x - prev[0]) <= T.FROZEN_TOL_MM
                         and abs(y - prev[1]) <= T.FROZEN_TOL_MM and v == 0)
                frozen = frozen + 1 if still else 0
                prev = (x, y)
            xs.append(x); ys.append(y); vs.append(v)

            if n <= calib_frames:                       # clutter-map calibration
                for t in targets:
                    if t[2] == 0:
                        calib.append((round(t[0] / 100) * 100, round(t[1] / 100) * 100))
                if n == calib_frames:
                    cells = collections.Counter(calib)
                    cmap = np.array([c for c, k in cells.items() if k >= 0.2 * max(len(calib), 1)]
                                    ).reshape(-1, 2)
                    print(f"Calibration done: clutter map = {cmap.tolist()}")
                    if plot:
                        plot.set_clutter(cmap)
                state = "calibrating"
            elif n >= W and (n - W) % S == 0:            # one decision per step
                X, Y, V = np.array(xs), np.array(ys), np.array(vs)
                f, rng, med = T.window_features(X, Y, V, hz)
                stage = T.clutter_stage(f, rng, med, frozen, hz, cmap)
                if stage == "classify":
                    p_h = model.predict_proba(np.array([[f[c] for c in feats]]))[0][human_idx]
                    recent.append("human" if p_h >= 0.5 else "non_human")
                    state = max(set(recent), key=recent.count)
                else:
                    recent.clear()
                    state, p_h = stage, float("nan")
                counts[state] += 1
                t_s = n / hz
                pos = f"x={x / 1000:+.2f} m  y={y / 1000:.2f} m  v={v:+4.0f} cm/s" if tg else "no target"
                print(f"[{t_s:6.1f}s] {LABELS[state][0]:26s} p(human)={p_h:4.2f}  {pos}")
                if logw:
                    logw.writerow([round(t_s, 2), state, round(p_h, 3), x, y, v])
                if plot:
                    extra = (f"p(human)       {p_h:5.2f}\n"
                             f"doppler_excess {f.get('doppler_excess', float('nan')):5.2f}  "
                             f"moving_frac {f.get('moving_frac', float('nan')):4.2f}\n"
                             f"{pos}")
                    plot.update(X, Y, state, extra)
            if plot and n % 4 == 0:
                if not plot.alive():
                    break
                if state in ("calibrating", "warmup"):
                    plot.update(np.array(xs), np.array(ys), state, "")
    except KeyboardInterrupt:
        pass
    finally:
        if logf:
            logf.close()
    total = sum(counts.values())
    if total:
        print("\nTime share of decisions:")
        for k, c in counts.most_common():
            print(f"  {LABELS[k][0]:26s} {100 * c / total:5.1f}%")
    print(f"{n} frames in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
