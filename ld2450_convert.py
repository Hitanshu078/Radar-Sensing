"""Convert an HLK-LD2450_TOOL recording folder (RadarData_*.dat) into the
dataset schema of the mid-sem report (Table 8): one row per (frame, target),
plus a target_id=0 row for frames with no targets.

Usage (normally called for you by build_dataset.py):
  python ld2450_convert.py <recording_folder> --session 2026-11-01_E1_S2_P01 \
      --scenario S2 --environment E1 --participant P01 [--truth-count 1] \
      [--annotations ann.csv] [--clap-s 3.2] [--out dataset/]

Timestamps: the PC tool stores no per-frame time. Start time is taken from the
folder name (YYYY_MM_DD_HH_MM_SS) and end time from the .dat file's mtime;
frames are spread uniformly between them (host_time_estimated=1).

Optional annotations CSV (times in seconds from recording start, after the
clap offset is applied): start_s,end_s,label_presence,truth_count
"""
import argparse, csv, datetime as dt, glob, math, os, struct, sys

HEADER, TAIL, FRAME_LEN = b"\xaa\xff\x03\x00", b"\x55\xcc", 30
DEFAULT_HZ = 19.0  # measured from file timestamps (29 Nov recordings)


def dec(raw):
    """LD2450 sign-magnitude with inverted sign bit: MSB=1 -> positive."""
    return raw - 0x8000 if raw & 0x8000 else -raw


def parse_frames(data):
    frames, bad, i = [], 0, 0
    while True:
        i = data.find(HEADER, i)
        if i < 0 or i + FRAME_LEN > len(data):
            break
        if data[i + 28:i + 30] != TAIL:
            bad += 1
            i += 1
            continue
        targets = []
        for k in range(3):
            x, y, v, res = struct.unpack_from("<HHHH", data, i + 4 + 8 * k)
            if x == y == v == res == 0:
                continue
            targets.append((k + 1, dec(x), dec(y), dec(v), res))
        frames.append(targets)
        i += FRAME_LEN
    return frames, bad


def default_target_label(scenario):
    if scenario in ("S1", "S2", "S3", "S4", "S6"):
        return "human"
    if scenario == "S5":
        return "non_human"
    if scenario == "S0":
        return "ghost"  # empty room: any reported target is a false positive
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--session", required=True)
    ap.add_argument("--scenario", default="unknown")
    ap.add_argument("--environment", default="unknown")
    ap.add_argument("--participant", default="unknown")
    ap.add_argument("--truth-count", type=int, default=None,
                    help="people present for the whole session (if constant)")
    ap.add_argument("--annotations", help="CSV: start_s,end_s,label_presence,truth_count")
    ap.add_argument("--clap-s", type=float, default=0.0,
                    help="radar time (s) of the sync clap; annotation times are relative to it")
    ap.add_argument("--gt-x", type=int, help="ground-truth marker x (mm), S1 single-marker sessions")
    ap.add_argument("--gt-y", type=int)
    ap.add_argument("--duration-s", type=float, default=None,
                    help="true recording length from a stopwatch (fixes frame rate)")
    ap.add_argument("--hz", type=float, default=None,
                    help="known frame rate (from data/sessions.csv); overrides timestamps")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--out", default="dataset")
    a = ap.parse_args()

    dats = sorted(glob.glob(os.path.join(a.folder, "RadarData_*.dat")),
                  key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    if not dats:
        sys.exit("no RadarData_*.dat in " + a.folder)
    data = b"".join(open(p, "rb").read() for p in dats)
    frames, bad = parse_frames(data)
    n = len(frames)

    # Start time: folder name, else the tool's own record in FILE_Radar_Config.ini
    # (dataPath = YYYY_MM_DD_HH_MM_SS survives folder renames).
    start = None
    for cand in [os.path.basename(os.path.normpath(a.folder))]:
        try:
            start = dt.datetime.strptime(cand, "%Y_%m_%d_%H_%M_%S")
        except ValueError:
            pass
    ini = os.path.join(a.folder, "FILE_Radar_Config.ini")
    if start is None and os.path.exists(ini):
        for line in open(ini, errors="ignore"):
            if line.strip().startswith("dataPath"):
                try:
                    start = dt.datetime.strptime(line.split("=", 1)[1].strip(), "%Y_%m_%d_%H_%M_%S")
                except ValueError:
                    pass
    if a.hz:
        dur = n / a.hz
    elif a.duration_s:
        # Best: stopwatch duration measured between the start/end claps.
        dur = a.duration_s
    elif start is not None and abs(os.path.getmtime(dats[-1]) - start.timestamp()) < 6 * 3600:
        # mtime is only trustworthy if the file was not copied/moved later.
        dur = os.path.getmtime(dats[-1]) - start.timestamp()
    else:
        dur = n / DEFAULT_HZ
        print(f"[WARN] no reliable duration: assuming {DEFAULT_HZ} Hz. "
              f"Pass --duration-s from your stopwatch next time.")
    if start is None:
        start = dt.datetime.fromtimestamp(os.path.getmtime(dats[-1])) - dt.timedelta(seconds=dur)
    end = start + dt.timedelta(seconds=dur)
    period = dur / n if n else 0.0

    segs = []
    if a.annotations:
        with open(a.annotations, newline="") as f:
            for r in csv.DictReader(f):
                segs.append((float(r["start_s"]) + a.clap_s, float(r["end_s"]) + a.clap_s,
                             int(r["label_presence"]), int(r["truth_count"])))

    def frame_labels(t_s):
        for s, e, p, c in segs:
            if s <= t_s < e:
                return p, c
        if a.truth_count is not None:
            return int(a.truth_count > 0), a.truth_count
        if a.scenario == "S0":
            return 0, 0
        return "", ""

    tlabel = default_target_label(a.scenario)
    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, a.session + ".csv")
    cols = ["session_id", "host_time", "host_time_estimated", "t_ms", "frame_id", "target_id",
            "n_targets", "x_mm", "y_mm", "v_cms", "res_mm", "range_mm", "az_deg",
            "label_presence", "label_target", "truth_count", "gt_x_mm", "gt_y_mm",
            "scenario", "environment", "participant_id"]
    rows = 0
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for fid, targets in enumerate(frames):
            t_s = fid * period
            ht = (start + dt.timedelta(seconds=t_s)).isoformat(timespec="milliseconds")
            pres, cnt = frame_labels(t_s)
            meta = [a.scenario, a.environment, a.participant]
            gt = [a.gt_x if a.gt_x is not None else "", a.gt_y if a.gt_y is not None else ""]
            base = [a.session, ht, 1, round(t_s * 1000), fid]
            if not targets:
                w.writerow(base + [0, 0, "", "", "", "", "", "", pres, "", cnt] + gt + meta)
                rows += 1
            for tid, x, y, v, res in targets:
                rng = math.hypot(x, y)
                az = math.degrees(math.atan2(x, y))
                w.writerow(base + [tid, len(targets), x, y, v, res, round(rng, 1), round(az, 2),
                                   pres, tlabel, cnt] + gt + meta)
                rows += 1

    with_t = sum(1 for t in frames if t)
    if a.quiet:
        print(f"  {a.session:42s} frames={n:5d}  detected={100 * with_t / max(n, 1):3.0f}%  "
              f"{n / dur if dur else 0:4.1f} Hz  corrupt={bad}")
        return
    print(f"files: {len(dats)}  bytes: {len(data)}  frames: {n}  corrupt/partial: {bad}")
    print(f"start {start}  end {end}  duration {dur:.1f}s  ~{n / dur:.1f} Hz" if dur > 0 else "")
    print(f"frames with >=1 target: {with_t} ({100 * with_t / max(n, 1):.0f}%)  rows: {rows}")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
