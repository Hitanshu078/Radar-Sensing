"""
Radar Human vs Non-Human Pipeline (v2)
======================================
HLK-LD2450 24 GHz FMCW radar (x, y, v per target) -> presence detection +
human / non-living classification.

What changed vs v1 (and why):
  * Evaluation = leave-one-GROUP-out (session by default, or participant /
    object / distance via --group-by). v1 split each session 70/30 in time,
    so the model was tested on the same recording it trained on.
  * Frame-based, gap-aware 5 s windows. Frames with no detection stay in the
    window (coverage feature) instead of being silently removed.
  * Range-invariant physics features. Absolute position AND quantities that
    scale with distance (lateral jitter in mm) are excluded; lateral motion is
    measured as angular spread instead. A range-only baseline is reported to
    prove the confound is gone.
  * Doppler-vs-displacement consistency: a fan/pendulum shows Doppler but
    goes nowhere; a walking person's Doppler matches their range change; a
    still person shows neither.
  * Stray-detection (jump) rejection inside each window.
  * Rule stage before the classifier: static clutter (multipath ghosts,
    reflectors) is rejected by a near-zero-spread rule; empty-room sessions
    are used to measure false alarms instead of being dropped.
  * Causal temporal smoothing (majority of the last N windows) as a deployable
    real-time decision, reported separately from raw window accuracy.
  * Optional sessions_manifest.csv carries label / participant / object /
    distance / true frame rate per session.

Usage (step 2 of 2, after build_dataset.py):
    python train_evaluate.py                         # all three evaluations + final model
    python train_evaluate.py --group-by participant  # just one evaluation

Outputs:
    results/by_session/      hold out each recording        (main result)
    results/by_participant/  hold out each person
    results/by_object/       hold out each object type      (unseen-object test)
    results/model.joblib     final model + clutter map, used by live_demo.py
"""

import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────
DEFAULT_HZ = 19.0        # measured from file timestamps (29 Nov recordings)
                         # (>=14-17 Hz). Override per session in the manifest.
WINDOW_SEC = 5.0         # long enough to see "Doppler but no displacement"
STEP_SEC = 1.0
WARMUP_FRAMES = 5
MAX_RANGE_MM = 6000      # room-size gate; detections beyond = no detection
MIN_COVERAGE = 0.6       # window needs >=60% frames with a target to classify
JUMP_MM = 1000           # points >1 m from window median = stray detection
# Static-clutter rule. The LD2450 tracker can "freeze" a still person for up to
# ~55 s (sitting_close), so a short-window rule would delete real people. A
# frozen target counts as clutter only if it sits on a clutter-map point
# (learned from an empty-room calibration recording) or stays frozen > 90 s.
CLUTTER_MOVING = 0.05    # window must have almost no Doppler
CLUTTER_FROZEN_SEC = 90  # frozen this long anywhere -> clutter
CLUTTER_MAP_MM = 300     # within this of a calibrated clutter point -> clutter
CALIB_SEC = 60           # first 60 s of each empty-room recording = calibration
FROZEN_TOL_MM = 10
SMOOTH_N = 5             # causal majority vote over last N windows
V_SCALE_MM = 10.0        # v is in cm/s -> mm/s

LABEL_MAP = {"human": "human", "non_human": "non_human", "ghost": "non_human"}
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data", "processed")
SESSIONS_CSV = os.path.join(HERE, "data", "sessions.csv")
RESULTS_DIR = os.path.join(HERE, "results")

FEATURE_COLS = [
    "coverage",            # fraction of frames with a (gated) detection
    "radial_spread_mm",    # std of range: range resolution is distance-independent
    "az_spread_deg",       # lateral motion as an angle (range-invariant)
    "radial_speed_mm_s",   # actual radial path per second
    "moving_frac",         # fraction of frames with nonzero Doppler
    "v_absmean",
    "v_std",
    "sign_flip_rate",      # Doppler direction reversals per Doppler frame
    "v_r_corr",            # Doppler vs measured range change (consistency)
    "doppler_excess",      # log(Doppler-implied path / actual radial path)
    "net_vs_doppler",      # |range change| vs |sum of Doppler| (goes somewhere?)
    "jump_frac",           # fraction of stray detections in window
]


# ──────────────────────────────────────────────────────────
# Loading
# ──────────────────────────────────────────────────────────
def load_manifest(p=SESSIONS_CSV):
    if not os.path.exists(p):
        return {}
    m = pd.read_csv(p, dtype=str).fillna("")
    return {r["session_id"]: r.to_dict() for _, r in m.iterrows()}


def load_sessions(data_dir=DATA_DIR, manifest_path=SESSIONS_CSV, verbose=True):
    manifest = load_manifest(manifest_path)
    sessions = []
    for fp in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        df = pd.read_csv(fp)
        sid = str(df["session_id"].iloc[0])
        meta = manifest.get(sid, {})
        if manifest and not meta:
            print(f"  [SKIP] {sid}: not listed in sessions.csv")
            continue
        if meta.get("use", "1") == "0":
            print(f"  [SKIP] {sid}")
            continue
        raw = df["label_target"].dropna()
        label = meta.get("label") or (LABEL_MAP.get(raw.mode().iloc[0]) if len(raw) else None)
        if label not in ("human", "non_human"):
            print(f"  [SKIP] {sid}: no usable label")
            continue
        if meta.get("hz"):
            hz = float(meta["hz"])
        else:   # from converter timestamps (correct when --duration-s was used)
            span = df["t_ms"].max() / 1000.0
            nfr = df["frame_id"].nunique()
            hz = (nfr - 1) / span if span > 0 else DEFAULT_HZ
        info = {
            "session_id": sid,
            "label": label,
            "participant": meta.get("participant") or str(df["participant_id"].iloc[0]),
            "object": meta.get("object") or ("person" if label == "human" else "unknown_object"),
            "distance_m": meta.get("distance_m", ""),
            "hz": hz,
            "df": df,
        }
        sessions.append(info)
        if verbose:
            print(f"  [LOAD] {sid:42s} {label:10s} obj={info['object']:14s} "
                  f"part={info['participant']:5s} hz={hz:.1f}")
    return sessions


def session_track(df, max_range):
    """One position per frame (nearest-to-previous if several targets)."""
    frames = np.sort(df["frame_id"].unique())[WARMUP_FRAMES:]
    n = len(frames)
    pos = {f: i for i, f in enumerate(frames)}
    x, y, v = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    gx = gy = None
    t = df[(df["target_id"] > 0) & df["frame_id"].isin(pos)]
    if max_range:
        t = t[t["range_mm"] <= max_range]
    last = None
    for f, g in t.groupby("frame_id", sort=True):
        if len(g) > 1 and last is not None:
            d = np.hypot(g["x_mm"].values - last[0], g["y_mm"].values - last[1])
            row = g.iloc[int(np.argmin(d))]
        else:
            row = g.iloc[0]
        i = pos[f]
        x[i], y[i], v[i] = row["x_mm"], row["y_mm"], row["v_cms"]
        last = (x[i], y[i])
    if "gt_x_mm" in df and df["gt_x_mm"].notna().any():
        gx, gy = float(df["gt_x_mm"].dropna().iloc[0]), float(df["gt_y_mm"].dropna().iloc[0])
    return x, y, v, (gx, gy)


# ──────────────────────────────────────────────────────────
# Features
# ──────────────────────────────────────────────────────────
def safe_corr(a, b):
    if len(a) < 4 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def window_features(x, y, v, hz):
    ok = ~np.isnan(x)
    n = len(x)
    coverage = ok.mean()
    base = {"coverage": coverage}
    if ok.sum() < 10:
        return base, None, None
    xs, ys, vs = x[ok], y[ok], v[ok]
    mx, my = np.median(xs), np.median(ys)
    keep = np.hypot(xs - mx, ys - my) < JUMP_MM
    jump_frac = 1 - keep.mean()
    xs, ys, vs = xs[keep], ys[keep], vs[keep]
    if len(xs) < 10:
        return base, None, None

    r = np.hypot(xs, ys)
    az = np.degrees(np.arctan2(xs, ys))
    dr = np.diff(r)
    dur = n / hz
    radial_path = np.sum(np.abs(dr))
    doppler_path = np.sum(np.abs(vs)) * V_SCALE_MM / hz
    doppler_net = abs(np.sum(vs)) * V_SCALE_MM / hz
    nz = vs[vs != 0]

    f = {
        "coverage": coverage,
        "radial_spread_mm": float(np.std(r)),
        "az_spread_deg": float(np.std(az)),
        "radial_speed_mm_s": radial_path / dur,
        "moving_frac": float(np.mean(vs != 0)),
        "v_absmean": float(np.mean(np.abs(vs))),
        "v_std": float(np.std(vs)),
        "sign_flip_rate": float(np.mean(np.diff(np.sign(nz)) != 0)) if len(nz) > 2 else 0.0,
        "v_r_corr": safe_corr(vs[1:], dr),
        "doppler_excess": float(np.log1p(doppler_path / (radial_path + 1.0))),
        "net_vs_doppler": float(np.log1p(abs(r[-1] - r[0]) / (doppler_net + 1.0))),
        "jump_frac": float(jump_frac),
    }
    return f, float(np.median(r)), (float(np.median(xs)), float(np.median(ys)))


def frozen_runs(x, y, v):
    """Per frame: how many consecutive frames the target has sat still."""
    run = np.zeros(len(x), dtype=int)
    prev, r = None, 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            run[i] = r
            continue
        still = (prev is not None and abs(x[i] - prev[0]) <= FROZEN_TOL_MM
                 and abs(y[i] - prev[1]) <= FROZEN_TOL_MM and v[i] == 0)
        r = r + 1 if still else 0
        prev = (x[i], y[i])
        run[i] = r
    return run


def calibrate_clutter_map(sessions, max_range):
    """Fixed-reflector positions from the first CALIB_SEC of empty-room runs."""
    pts = []
    for s in sessions:
        if s["object"] != "static_clutter":
            continue
        x, y, v, _ = session_track(s["df"], None)   # no range gate: map everything
        n = int(CALIB_SEC * s["hz"])
        xs, ys, vs = x[:n], y[:n], v[:n]
        ok = ~np.isnan(xs) & (vs == 0)
        if ok.sum() < 10:
            continue
        p = np.round(np.c_[xs[ok], ys[ok]] / 100) * 100   # 10 cm cells
        cells, counts = np.unique(p, axis=0, return_counts=True)
        for c, k in zip(cells, counts):
            if k >= 0.2 * ok.sum():
                pts.append(tuple(c))
    pts = sorted(set(pts))
    print(f"  Clutter map ({len(pts)} points, from empty-room calibration): {pts}")
    return np.array(pts) if pts else np.zeros((0, 2))


def clutter_stage(f, rng, med, frozen_frames, hz, cmap):
    """Rule stage shared by training and the live demo."""
    if f["coverage"] < MIN_COVERAGE or rng is None:
        return "no_detection"
    if f["moving_frac"] < CLUTTER_MOVING and (
            frozen_frames >= CLUTTER_FROZEN_SEC * hz
            or (len(cmap) and np.min(np.hypot(cmap[:, 0] - med[0], cmap[:, 1] - med[1])) < CLUTTER_MAP_MM)):
        return "clutter_rule"
    return "classify"


def build_windows(sessions, max_range, cmap=None):
    rows = []
    if cmap is None:
        cmap = calibrate_clutter_map(sessions, max_range)
    for s in sessions:
        x, y, v, gt = session_track(s["df"], max_range)
        s["track"] = (x, y, v, gt)
        froz = frozen_runs(x, y, v)
        W, S = int(round(WINDOW_SEC * s["hz"])), int(round(STEP_SEC * s["hz"]))
        calib_frames = int(CALIB_SEC * s["hz"]) if s["object"] == "static_clutter" else 0
        for k, st in enumerate(range(0, len(x) - W + 1, S)):
            f, rng, med = window_features(x[st:st + W], y[st:st + W], v[st:st + W], s["hz"])
            if st < calib_frames:
                stage = "calibration"
            else:
                stage = clutter_stage(f, rng, med, froz[st + W - 1], s["hz"], cmap)
            rows.append({**{c: f.get(c, np.nan) for c in FEATURE_COLS},
                         "range_mm": rng, "win": k, "stage": stage,
                         "session_id": s["session_id"], "label": s["label"],
                         "participant": s["participant"], "object": s["object"],
                         "distance_m": s["distance_m"]})
    w = pd.DataFrame(rows)
    print(f"\n  Windows: {len(w):,}  ({WINDOW_SEC:.0f}s window, {STEP_SEC:.0f}s step)")
    print(w.groupby(["label", "stage"]).size().unstack(fill_value=0).to_string(), "\n")
    return w


# ──────────────────────────────────────────────────────────
# Model / evaluation
# ──────────────────────────────────────────────────────────
def make_clf():
    return RandomForestClassifier(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def causal_smooth(preds):
    out, hist = [], []
    for p in preds:
        hist = (hist + [p])[-SMOOTH_N:]
        out.append(max(set(hist), key=hist.count))
    return out


def group_out_eval(w, group_col, cols):
    """Leave-one-group-out. Returns window table with pred / pred_smooth."""
    w = w.copy()
    w["pred"] = None
    skipped = []
    for g in w[group_col].unique():
        test = w[group_col] == g
        train = (~test) & (w["stage"] == "classify")
        if w.loc[train, "label"].nunique() < 2:
            skipped.append(g)
            continue
        clf = make_clf().fit(w.loc[train, cols], w.loc[train, "label"])
        tc = test & (w["stage"] == "classify")
        if tc.any():
            w.loc[tc, "pred"] = clf.predict(w.loc[tc, cols])
    w.loc[w["stage"] == "clutter_rule", "pred"] = "non_human"
    w.loc[w["stage"] == "no_detection", "pred"] = "no_detection"
    w = w[~w[group_col].isin(skipped) & (w["stage"] != "calibration")].copy()
    # End-to-end system decision: is a human present?
    w["truth"] = np.where(w["label"] == "human", "human", "no_human")
    w["decision"] = np.where(w["pred"] == "human", "human", "no_human")
    w["decision_smooth"] = None
    for sid, idx in w.groupby("session_id").groups.items():
        sub = w.loc[idx].sort_values("win")
        w.loc[sub.index, "decision_smooth"] = causal_smooth(list(sub["decision"]))
    return w, skipped


def detection_table(w, sessions):
    rows = []
    for s in sessions:
        sid = s["session_id"]
        sw = w[w["session_id"] == sid]
        if sw.empty:
            continue
        x, y, _, (gx, gy) = s["track"]
        ok = ~np.isnan(x)
        minutes = len(x) / s["hz"] / 60
        r = {"session_id": sid, "label": s["label"], "object": s["object"],
             "frames_detected_%": round(100 * ok.mean(), 1),
             "acc_raw": round((sw["decision"] == sw["truth"]).mean(), 3),
             "acc_smooth": round((sw["decision_smooth"] == sw["truth"]).mean(), 3),
             "clutter_rule_%": round(100 * (sw["stage"] == "clutter_rule").mean(), 1),
             "no_detection_%": round(100 * (sw["stage"] == "no_detection").mean(), 1)}
        if s["label"] == "non_human":
            # false alarm = a "human" decision while no human is present
            is_h = (sw.sort_values("win")["decision_smooth"] == "human").astype(int).values
            events = int(is_h[0] + np.sum(np.diff(is_h) == 1)) if len(is_h) else 0
            r["false_alarms_per_min"] = round(events / max(minutes, 1e-9), 2)
            r["false_alarm_time_%"] = round(100 * is_h.mean(), 1)
        if gx is not None and ok.any():
            r["loc_err_median_mm"] = round(float(np.median(np.hypot(x[ok] - gx, y[ok] - gy))), 0)
        rows.append(r)
    return pd.DataFrame(rows)


def save_plots(out_dir, cm, labels, imp_df, det):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [INFO] matplotlib not installed - skipping plots.")
        return
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues", values_format="d")
    ax.set_title("Leave-one-group-out, smoothed decisions")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="steelblue")
    ax.invert_yaxis(); ax.set_xlabel("Importance"); ax.set_title("Feature importances (final model)")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "feature_importances.png"), dpi=150); plt.close(fig)

    d = det.sort_values(["label", "session_id"])
    fig, ax = plt.subplots(figsize=(8, 0.35 * len(d) + 1.5))
    colors = ["#2a7ab9" if l == "human" else "#d9822b" for l in d["label"]]
    ax.barh(d["session_id"].str.replace("session_", ""), d["acc_smooth"], color=colors)
    ax.axvline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlim(0, 1); ax.invert_yaxis()
    ax.set_xlabel("Accuracy on held-out session (blue = human, orange = non-human)")
    ax.set_title("Per-session accuracy, never seen in training")
    fig.tight_layout(); fig.savefig(os.path.join(out_dir, "per_session_accuracy.png"), dpi=150); plt.close(fig)


# ──────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────
def evaluate(sessions, w, group_by, out_dir):
    """Leave-one-<group_by>-out evaluation; writes reports + plots to out_dir."""
    class A:
        pass
    a = A()
    a.group_by, a.out = group_by, out_dir
    os.makedirs(a.out, exist_ok=True)

    print("=" * 64 + f"\nResults: leave-one-{a.group_by}-out\n" + "=" * 64)
    ev, skipped = group_out_eval(w, a.group_by, FEATURE_COLS)
    if skipped:
        print(f"  [WARN] could not test groups {skipped}: training set would contain only "
              f"one class. Record more variety for that group.")
    labels = ["human", "no_human"]
    bacc_raw = balanced_accuracy_score(ev["truth"], ev["decision"])
    bacc_s = balanced_accuracy_score(ev["truth"], ev["decision_smooth"].astype(str))
    rep = classification_report(ev["truth"], ev["decision_smooth"].astype(str), labels=labels,
                                digits=4, zero_division=0)
    cm = confusion_matrix(ev["truth"], ev["decision_smooth"].astype(str), labels=labels)
    cl = ev[ev["stage"] == "classify"]
    bacc_clf = balanced_accuracy_score(cl["label"], cl["pred"])
    print("  END-TO-END 'is a human present?' (rules + classifier):")
    print(f"  Balanced accuracy  raw windows: {bacc_raw:.3f}   smoothed (last {SMOOTH_N}): {bacc_s:.3f}")
    print(rep)
    print("  Confusion matrix (rows = truth, cols = decision):", labels)
    print(cm)
    print(f"\n  Classifier alone (human vs moving non-human, windows that reached it): "
          f"balanced acc {bacc_clf:.3f}")

    print("\n" + "=" * 64 + "\nSanity checks\n" + "=" * 64)
    rw = w[w["stage"] == "classify"].copy()
    ev_r, _ = group_out_eval(rw, a.group_by, ["range_mm"])
    er = ev_r[ev_r["stage"] == "classify"]
    bacc_range = balanced_accuracy_score(er["label"], er["pred"])
    print(f"  Range-only baseline: {bacc_range:.3f}  (near 0.5 = distance is not a shortcut; "
          f"near 1.0 = classes were recorded at different distances -> dataset confound)")
    tr_parts, te_parts = [], []
    for _, g in rw.groupby("session_id"):
        k = int(len(g) * 0.7); tr_parts.append(g.iloc[:k]); te_parts.append(g.iloc[k:])
    tr, te = pd.concat(tr_parts), pd.concat(te_parts)
    bacc_chrono = balanced_accuracy_score(
        te["label"], make_clf().fit(tr[FEATURE_COLS], tr["label"]).predict(te[FEATURE_COLS]))
    print(f"  Same features, OLD within-session 70/30 split: {bacc_chrono:.3f}  "
          f"(optimistic; do not report as the main result)")
    hum_rule = (w[(w["label"] == "human")]["stage"] == "clutter_rule").mean()
    print(f"  Human windows wrongly removed by clutter rule: {100 * hum_rule:.1f}%")

    print("\n" + "=" * 64 + "\nPer-session results\n" + "=" * 64)
    det = detection_table(ev, sessions)
    print(det.to_string(index=False))

    final = make_clf().fit(rw[FEATURE_COLS], rw["label"])
    imp_df = pd.DataFrame({"feature": FEATURE_COLS, "importance": final.feature_importances_}
                          ).sort_values("importance", ascending=False)

    # ── save ──
    det.to_csv(os.path.join(a.out, "per_session_results.csv"), index=False)
    ev.to_csv(
        os.path.join(a.out, "window_predictions.csv"), index=False)
    with open(os.path.join(a.out, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(f"EVALUATION: leave-one-{a.group_by}-out (no recording is ever in both train and test)\n")
        f.write(f"Window {WINDOW_SEC}s / step {STEP_SEC}s / smoothing last {SMOOTH_N} windows\n")
        f.write("=" * 64 + "\n")
        f.write("END-TO-END 'is a human present?' (clutter rules + classifier)\n")
        f.write(f"Balanced accuracy (raw windows):      {bacc_raw:.4f}\n")
        f.write(f"Balanced accuracy (smoothed, causal): {bacc_s:.4f}\n\n")
        f.write(rep + "\n")
        f.write(f"CONFUSION MATRIX (smoothed) labels={labels}\n{cm}\n\n")
        f.write(f"Classifier alone (human vs moving non-human): balanced acc {bacc_clf:.4f}\n\n")
        f.write("SANITY CHECKS\n")
        f.write(f"  range-only baseline balanced acc: {bacc_range:.4f}\n")
        f.write(f"  old within-session split (optimistic): {bacc_chrono:.4f}\n")
        f.write(f"  human windows removed by clutter rule: {100 * hum_rule:.1f}%\n")
        if skipped:
            f.write(f"  untestable groups (single-class training): {skipped}\n")
        f.write("\nPER-SESSION\n" + det.to_string(index=False) + "\n\n")
        f.write("FEATURE IMPORTANCES (final model)\n" + imp_df.to_string(index=False) + "\n")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump({"group_by": a.group_by, "balanced_acc_raw": bacc_raw,
                   "balanced_acc_smoothed": bacc_s, "classifier_only": bacc_clf, "range_only_baseline": bacc_range,
                   "old_chrono_split": bacc_chrono}, f, indent=2)
    save_plots(a.out, cm, labels, imp_df, det)
    print(f"\n  Saved -> {os.path.relpath(a.out, HERE)}/")
    return {"group_by": group_by, "bacc": bacc_s, "clf": bacc_clf, "range": bacc_range,
            "chrono": bacc_chrono, "skipped": skipped}


def train_final(w, cmap, max_range, out_dir):
    """Final model on ALL data, saved with everything live_demo.py needs."""
    import joblib
    rw = w[w["stage"] == "classify"]
    final = make_clf().fit(rw[FEATURE_COLS], rw["label"])
    path = os.path.join(out_dir, "model.joblib")
    joblib.dump({"model": final, "features": FEATURE_COLS, "clutter_map": cmap,
                 "config": {"window_sec": WINDOW_SEC, "step_sec": STEP_SEC, "hz": DEFAULT_HZ,
                            "max_range_mm": max_range, "smooth_n": SMOOTH_N}}, path)
    imp = sorted(zip(final.feature_importances_, FEATURE_COLS), reverse=True)
    print("  Top features: " + ", ".join(f"{n} ({v:.2f})" for v, n in imp[:5]))
    print(f"  Saved final model -> {os.path.relpath(path, HERE)}")


def main():
    ap = argparse.ArgumentParser(description="Train + evaluate the radar human/non-human pipeline")
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--sessions", default=SESSIONS_CSV)
    ap.add_argument("--out", default=RESULTS_DIR)
    ap.add_argument("--group-by", default="all",
                    choices=["all", "session_id", "participant", "object"],
                    help="what to hold out in each evaluation fold (default: all three)")
    ap.add_argument("--max-range", type=float, default=MAX_RANGE_MM)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("=" * 64 + "\nSTEP 1  Load sessions\n" + "=" * 64)
    sessions = load_sessions(a.data_dir, a.sessions)

    print("\n" + "=" * 64 + "\nSTEP 2  Tracks + 5 s windows + rule stage\n" + "=" * 64)
    cmap = calibrate_clutter_map(sessions, a.max_range)
    w = build_windows(sessions, a.max_range, cmap)

    groups = ["session_id", "participant", "object"] if a.group_by == "all" else [a.group_by]
    names = {"session_id": "by_session", "participant": "by_participant", "object": "by_object"}
    summary = []
    for g in groups:
        print("\n" + "#" * 64 + f"\n#  EVALUATION: hold out each {g}\n" + "#" * 64)
        summary.append(evaluate(sessions, w, g, os.path.join(a.out, names[g])))

    print("\n" + "=" * 64 + "\nFINAL MODEL (all data) for the live demo\n" + "=" * 64)
    train_final(w, cmap, a.max_range, a.out)

    print("\n" + "=" * 64 + "\nSUMMARY (balanced accuracy on data never seen in training)\n" + "=" * 64)
    print(f"  {'held out':14s} {'end-to-end':>11s} {'classifier':>11s} {'range-only':>11s}")
    for r in summary:
        extra = f"   (untestable: {', '.join(map(str, r['skipped']))})" if r["skipped"] else ""
        print(f"  {r['group_by']:14s} {r['bacc']:11.3f} {r['clf']:11.3f} {r['range']:11.3f}{extra}")
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()
