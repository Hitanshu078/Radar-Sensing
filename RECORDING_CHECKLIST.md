# Recording Checklist: only what's still missing

The sensor stays in the **same position** as the earlier recordings, so new data lines up with the old data.
Priority: 🔴 must have · 🟠 strongly recommended · 🟢 if time allows.
Default length: **3 min** per recording.

## Already recorded (do NOT repeat)

- **Empty room:** empty_room. This also serves as the clutter-map calibration.
- **Fan:** fanspeed1, fanspeed3, fanspeed4 (ceiling fan, about 4.2 m from the sensor).
- **Person P01 at 1–3 m:**
  - still: standing still (two recordings), sitting still close, sitting still with movement, lying still;
  - moving: walking slowly, left to right, diagonally, random slow, random fast, moving across grid;
  - wait and leave.

- **Recorded 29 Nov:**
  - bottle pendulum (1.46 m);
  - cloth hanging (1.46 m, fan ON);
  - P01 standing still, sitting still and walking at 3.5 m.

## ▶ NEXT ROUND (after the 29 Nov check): record only these, ~30 min

| # | Recording | Why |
|---|---|---|
| N1 | **Pendulum, 2nd recording, hung at a DIFFERENT spot ~2.5–3 m**, 3 min | Only 1 pendulum recording: the held-out test is currently "never-seen object" (~0%). With a 2nd recording it gave ~0.5–0.6. |
| N2 | **Cloth, 2nd recording at that same new spot**, fan ON, 3 min | Same reason (a 2nd recording gave ~0.7–1.0). |
| N3 | **P01 sitting with fidgeting / hand movement at ~1.5 m, exactly where the old hook was**, 3 min | Pendulum and cloth were both at 1.46 m, so distance still separates the classes (range-only baseline 0.93). |
| N4 | **Second person P02: standing still at 2 m** (3 min) + **random walking** (3 min) | Every human recording is still the same person. |
| N5 🟢 | Pendulum swinging **toward/away from** the sensor instead of sideways | Shows swing direction doesn't matter. |

## What's missing, and why it matters (original plan)

1. **Non-human distance:** all non-human data is at 4.2 m, so distance alone separates the classes (range-only baseline = 0.985). The sensor stays put, so the fan stays at 4.2 m. To break this shortcut, we need **people at ~4 m** and **objects at 2–3 m**.
2. **One object only:** there is only one non-living object, the ceiling fan. We need at least one more so that `--group-by object` can be tested.
3. **One person only:** there is only one person. We need at least one more so that `--group-by participant` can be tested.
4. **No position ground truth:** "single human detection is accurate" can't be measured yet.

---

## Rules for every new recording

- [ ] **Clap and start a phone stopwatch** at the start and end. Write the duration down for `--duration-s`.
- [ ] **Never rename the `YYYY_MM_DD_HH_MM_SS` folder.** Copy it, and note the name in the log.
- [ ] Sensor in the **old spot, at the old height and tilt**. Compare against a photo before starting.
- [ ] **Ceiling fan OFF**, unless the item says otherwise.
- [ ] Whoever pushes or starts an object stands **behind the sensor**, outside its ±60° view.
- [ ] Nobody else walks in front. If someone does, note the time.

---

## A. New non-living movers (most important)

| # | Recording | Where | Count | Pri |
|---|---|---|---|---|
| A1 | **Pendulum**: steel bottle or tumbler on a 0.5–1 m string. Wrap it in foil if it isn't metal. Hang it from a door frame, clothesline, or a broom across two chairs or bunk rails. Re-push gently when it slows. | **2 m** and **3 m** in front | 2 × 2 | 🔴 |
| A2 | **Towel or shirt on a hanger** fluttering under the ceiling fan (fan ON). A wet towel reflects better. | wherever it hangs, ideally 2–3 m | 2 | 🟠 |
| A3 | **Door swinging**: open and close every ~3 s, pulled with a string or pushed from behind the sensor | if a door is in view | 2 | 🟠 |
| A4 | **Curtain** moving in the fan or window breeze | if one is in view | 1 | 🟢 |
| A5 | **Table fan, oscillation ON**, 1–1.5 m away, palm-sized foil taped to the **back of the motor housing**. **Never put anything on the blades.** | 1.5 m | 2 | 🟢 |
| A6 | **Rolling object**: ball or steel bottle rolled across the floor | 2 m | 1 | 🟢 (limitation demo) |
| A7 | **Ceiling fan at the speeds you skipped** (2 and 5) | same as before | 2 | 🟢 (fanspeed1 currently fails; more fan speeds help) |

## B. Humans, at the fan's distance and with new people

| # | Recording | Who | Pri |
|---|---|---|---|
| B1 | **Standing still at ~4 m**, near where the fan is detected, fan OFF | P01 + P02 | 🔴 |
| B2 | **Sitting still at ~4 m**, fan OFF | P01 + P02 | 🔴 |
| B3 | **Walking around in the 3.5–4.5 m zone**, fan OFF | P01 + P02 | 🔴 |
| B4 | **New person: standing still at 2 m** | P02 (P03 if possible) | 🔴 |
| B5 | **New person: random walking** across the room | P02 (P03 if possible) | 🔴 |
| B6 | **New person: sitting still at 2 m** | P02 (P03 if possible) | 🟠 |
| B7 | **Slow back-and-forth in a short 1 m line** at 2 m. This looks most like a pendulum, so it's a hard negative. | P01 | 🟠 |

## C. Position ground truth

| # | Recording | Pri |
|---|---|---|
| C1 | Tape marks at **1, 2, 3, 4 m straight ahead** and **2 m at ±30°**. One person stands **30 s on each mark**, one recording per mark (~30 s each). Convert each with `--gt-x / --gt-y` in mm (e.g. 2 m ahead = `--gt-x 0 --gt-y 2000`). | 🟠 |

## D. End-to-end demo (for the presentation)

| # | Recording | Pri |
|---|---|---|
| D1 | **Fan ON → person walks in → sits ~1 min → leaves → fan keeps running.** Note the times when the person enters and leaves. | 🟠 |

---

## Minimum set if you only get one evening (~1.5 h)

**A1** (pendulum at 2 m and 3 m) · **B1 + B3** for P01 and P02 · **B4 + B5** for P02.
That breaks the distance shortcut, adds a second object, and adds a second person.

---

## After recording

```bash
# 1. copy the tool's folder to data/raw/<session_id>/  e.g. data/raw/nonhuman_pendulum_bottle_2.5m
# 2. add a row to data/sessions.csv (leave hz blank: it is read from the file timestamps)
#    nonhuman_pendulum_bottle_2.5m,non_human,pendulum,bottle pendulum swinging,none,2.5,,1,2026-12-01,<original folder>,
# 3. convert everything + run all three evaluations
python build_dataset.py
python train_evaluate.py
```

Check: the **range-only baseline** should fall from 0.985 toward ~0.5–0.7. If it stays near 1.0, people and objects still sit at different distances.

## Log template

| folder name | session_id | item | object / person | distance | stopwatch s | notes |
|---|---|---|---|---|---|---|
| 2026_12_01_20_10_05 | session_pendulum_2m_a | A1 | steel bottle | 2 m | 182 | re-pushed at 1:30 |
