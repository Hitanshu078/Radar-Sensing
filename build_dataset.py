"""Step 1 of 2: convert every raw recording listed in data/sessions.csv.

    data/raw/<session_id>/RadarData_*.dat  ->  data/processed/<session_id>.csv

Adding a new recording:
  1. copy the radar tool's folder to data/raw/<session_id>/ (naming below)
  2. add one row to data/sessions.csv (leave hz blank to use file timestamps)
  3. python build_dataset.py && python train_evaluate.py

Naming:  human_<P##>_<activity>_<distance>   e.g. human_P02_walking_random_2m
         nonhuman_<object>_<detail>_<distance> e.g. nonhuman_pendulum_bottle_2.5m
         empty_room[_<suffix>]
"""
import argparse
import csv
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIO = {"human": "S2", "non_human": "S5", "static_clutter": "S0"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", default=os.path.join(HERE, "data", "sessions.csv"))
    ap.add_argument("--raw", default=os.path.join(HERE, "data", "raw"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "processed"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(a.sessions, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    listed = {r["session_id"] for r in rows}
    on_disk = {d for d in os.listdir(a.raw) if os.path.isdir(os.path.join(a.raw, d))}
    for d in sorted(on_disk - listed):
        print(f"  [WARN] data/raw/{d} is not in sessions.csv - skipped")

    print(f"Converting {len(rows)} sessions -> {os.path.relpath(a.out, HERE)}")
    ok = 0
    for r in rows:
        sid = r["session_id"]
        folder = os.path.join(a.raw, sid)
        if not os.path.isdir(folder):
            print(f"  [MISSING] {sid}: no folder data/raw/{sid}")
            continue
        scen = SCENARIO["static_clutter"] if r["object"] == "static_clutter" else SCENARIO[r["label"]]
        cmd = [sys.executable, os.path.join(HERE, "ld2450_convert.py"), folder,
               "--session", sid, "--scenario", scen, "--participant", r["participant"] or "none",
               "--out", a.out, "--quiet"]
        if r.get("hz"):
            cmd += ["--hz", r["hz"]]
        res = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(res.stdout)
        if res.returncode:
            print(f"  [ERROR] {sid}: {res.stderr.strip().splitlines()[-1]}")
        else:
            ok += 1
    print(f"Done: {ok}/{len(rows)} converted.")


if __name__ == "__main__":
    main()
