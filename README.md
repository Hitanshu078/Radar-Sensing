# Human vs Non-Living Motion Detection with a 24 GHz FMCW Radar (HLK-LD2450)

The HLK-LD2450 radar reports up to three moving targets as `(x, y, speed)`, but it cannot tell whether a target is a person or a ceiling fan.
This project adds a decision layer on top of the sensor's output that answers **"is a human present?"** It uses:

1. a **rule stage** that removes static clutter such as reflections and multipath ghosts, and
2. a **Random Forest classifier** trained on 12 motion features computed from 5-second windows of the radar track. The features do not depend on how far away the target is.

The same model runs live from the sensor (`live_demo.py`).

> **Result:** On recordings the model never saw during training, the end-to-end balanced accuracy is **0.784** (leave-one-recording-out, 23 recordings, 3,304 windows).
> An earlier version reported **92.3 %**, but that number came from a leaky split (training and testing on the same recordings). It is kept only for comparison. Read [Results](#6-results) and [Limitations](#8-limitations) before quoting any number.

---

## Contents

1. [Sensor](#1-sensor-hlk-ld2450)
2. [Test setup and recording conditions](#2-test-setup-and-recording-conditions)
3. [Dataset](#3-dataset)
4. [Pipeline](#4-pipeline)
5. [Model and training parameters](#5-model-and-training-parameters)
6. [Results](#6-results)
7. [Results history](#7-results-history-why-92--became-78)
8. [Limitations](#8-limitations)
9. [Repository layout](#9-repository-layout)
10. [Reproduce](#10-reproduce)
11. [Live demo](#11-live-demo)
12. [References](#12-references)

---

## 1. Sensor: HLK-LD2450

### 1.1 Manufacturer specifications

Source: *HLK-LD2450 Motion Target Detection and Tracking Module, Instruction Manual V1.00* (Table 4) and *LD2450 Serial Communication Protocol V1.03*, Shenzhen Hi-Link Electronic Co.

| Parameter | Value |
|---|---|
| Operating frequency band | **24.00 – 24.25 GHz** (ISM band) |
| Modulation | **FMCW** |
| Sweep bandwidth | **250 MHz** |
| Antenna | 1 transmitter, 2 receivers (1T2R), microstrip |
| Maximum detection distance | **6 m** |
| Field of view | Azimuth **±60°**, elevation (pitch) **±35°** |
| Targets tracked | Up to **3** at the same time |
| Data refresh rate (datasheet) | **10 Hz** (see §1.3: we measured ~19 Hz) |
| Interface | UART, **256000 baud**, 8N1, 3.3 V logic |
| Power supply | 5 V DC, supply rated > 200 mA, average current 120 mA |
| Operating temperature | −40 to 85 °C |
| Module size | 15 mm × 44 mm |
| Recommended mounting | Wall mount, 1.5 – 2 m high |

### 1.2 Values derived from the specifications

| Quantity | Formula | Value |
|---|---|---|
| Centre wavelength | λ = c / f, with f = 24.125 GHz | **≈ 12.4 mm** |
| Theoretical range resolution | ΔR = c / (2B), with B = 250 MHz | **≈ 0.60 m** |
| Distance-gate size the sensor reports | `res` field of every frame | **360 mm** (constant across all 65,176 detections in this dataset) |
| Speed quantisation | protocol unit | **1 cm/s** |

Two targets closer than about 0.6 m in range cannot be separated by range alone. The sensor's tracker separates them using angle as well, but this is one reason the classifier only uses one track per frame (§4.2).

### 1.3 Frame format and measured frame rate

Each frame is 30 bytes and little-endian:

```
AA FF 03 00 | target 1 (8 B) | target 2 (8 B) | target 3 (8 B) | 55 CC
              x:int16 mm  y:int16 mm  speed:int16 cm/s  gate:uint16 mm
```

The signed fields use an **inverted sign bit**: MSB = 1 means positive, so `value = raw − 0x8000`. MSB = 0 means negative, so `value = −raw`. An all-zero target slot means "no target". Parsing is in [`ld2450_convert.py`](ld2450_convert.py) (`dec()` and `parse_frames()`).

**The datasheet says 10 Hz. The recordings show about 19 Hz.** The HLK PC tool does not store a timestamp for each frame. We therefore estimated the rate per recording as follows:

* start time = the tool's folder name (`YYYY_MM_DD_HH_MM_SS`)
* end time = the last-modified time of `RadarData_*.dat`
* rate = frame count ÷ (end − start)

This gave **19.0 Hz** for 21 recordings and **11.1 Hz** for the two cloth recordings. The two cloth recordings also had several targets in most frames, which suggests the tool logs more slowly under load. The rate for each recording is stored in the `hz` column of [`data/sessions.csv`](data/sessions.csv). Every time-based feature uses this per-recording rate.

### 1.4 Communication channel: UART (serial)

The sensor talks to the PC over **UART**, a TTL-level serial link. The LD2450 has no USB of its own, so a **CP210x USB-to-UART adapter** turns the UART into a virtual COM port (`COM3`) on the PC. The recordings and the live demo both used this one channel. The module's other options (Bluetooth for the HLKRadarTool phone app, and the PC tool's network output, `EnableOutput = 0`) were **not used**.

| UART parameter | Value |
|---|---|
| Physical layer | TTL UART, **3.3 V** logic level (the module itself is powered from 5 V) |
| Baud rate | **256000** (factory default) |
| Frame format | **8N1**: 8 data bits, no parity, 1 stop bit, no flow control |
| Byte order | little-endian |
| Direction | **Sensor → PC:** data frames (`AA FF 03 00 … 55 CC`) sent continuously, with no polling needed. **PC → sensor:** only for configuration commands (`FD FC FB FA …` frames), which this project did not send. |
| Data rate on the line | 30 bytes/frame × ~19 frames/s ≈ 570 B/s. This is far below the link's capacity of about 25.6 kB/s (256000 baud ÷ 10 bits per byte). |

**Wiring** (module pin → CP210x adapter pin):

| LD2450 | CP210x adapter |
|---|---|
| 5V | 5V (VBUS) |
| GND | GND |
| TX | RX |
| RX | TX |

TX and RX are **crossed**: each side's transmit pin goes to the other side's receive pin. On Windows, the adapter needs the Silicon Labs CP210x driver. Only one program can open the COM port at a time.

### 1.5 Acquisition settings

| Setting | Value |
|---|---|
| Host software | HLK-LD2450_TOOL v1.1.4 (Windows) |
| USB-UART bridge | CP210x, `COM3`, 256000 baud |
| Tool config (from `FILE_Radar_Config.ini`) | background removal ON (`BGAccAvgCount = 128`), background-cluster removal ON, 24 range gates (0–23), detection type `RVA`, `objectMinEnergy = 30` |
| Live demo | reads the same frames directly over serial with `pyserial` ([`live_demo.py`](live_demo.py)) |

---

## 2. Test setup and recording conditions

| Item | Setting |
|---|---|
| Environment | One indoor room (hostel room). The same room was used for every recording. |
| Sensor placement | **Fixed position, height and tilt for every recording.** It was checked against a reference photo before each session. <!-- TODO: add mounting height (m) and tilt (°) --> |
| Usable area | Range gate of **6 m** (the sensor's rated maximum). Detections further away are treated as "no detection". |
| Fixed reflector | Static reflection at **(x = −2.7 m, y = 6.9 m)**, learned from the empty-room calibration (§4.3) |
| Ceiling fan | About **4.2 m** from the sensor. It was OFF for every recording except the fan and cloth recordings. |
| Object hook | About **1.46 m** in front of the sensor (bottle pendulum and hanging cloth) |
| Operator | Whoever started an object stood **behind the sensor**, outside its ±60° view |
| Participants | **P01** (author) and **P02** (a second participant). Both are adults. |
| Recording length | About 1.3 – 3.8 min each (median ≈ 2.4 min) |
| Recording dates | 2 Nov, 13 Nov, 29 Nov and 30 Nov 2026 |

**Ground truth:** Each recording contains a single condition (one person doing one activity, or one object with no person present). The recording-level label is therefore the label for every window in it. Recordings where a person enters or leaves midway (`wait_then_leave`) are excluded because they have no per-frame annotation.

---

## 3. Dataset

24 recordings were made and **23 are used**: **63,244 radar frames, about 57.9 minutes**.

| Recording | Class | Object / activity | Person | Median range (m) | Frame rate (Hz) | Duration (s) | Frames with a detection |
|---|---|---|---|---|---|---|---|
| `empty_room` | no human | static clutter only | – | – | 19.0 | 229 | 0.9 % within 6 m* |
| `nonhuman_ceiling_fan_speed1_4.2m` | non-human | ceiling fan, speed 1 | – | 4.2 | 19.0 | 106 | 96.9 % |
| `nonhuman_ceiling_fan_speed3_4.2m` | non-human | ceiling fan, speed 3 | – | 4.2 | 19.0 | 144 | 99.0 % |
| `nonhuman_ceiling_fan_speed4_4.2m` | non-human | ceiling fan, speed 4 | – | 4.2 | 19.0 | 173 | 95.2 % |
| `nonhuman_pendulum_bottle_1.5m` | non-human | swinging bottle pendulum | – | 1.5 | 18.9 | 134 | 98.4 % |
| `nonhuman_cloth_in_fan_breeze_1.5m_a` | non-human | cloth in the fan's breeze | – | 1.5 | 11.1 | 149 | 99.7 % |
| `nonhuman_cloth_in_fan_breeze_1.5m_b` | non-human | cloth in the fan's breeze | – | 1.5 | 11.1 | 196 | 86.0 % |
| `human_P01_standing_still_1-3m` | human | standing still | P01 | 2.0 | 19.0 | 183 | 99.9 % |
| `human_P01_standing_still_1.5-3m_b` | human | standing still | P01 | 2.2 | 19.0 | 146 | 99.8 % |
| `human_P01_standing_still_3.5m` | human | standing still | P01 | 3.4 | 19.0 | 143 | 96.6 % |
| `human_P01_sitting_still_1.5-3m` | human | sitting still | P01 | 1.7 | 19.0 | 149 | 99.8 % |
| `human_P01_sitting_still_3.5m` | human | sitting still | P01 | 3.5 | 19.0 | 157 | 93.4 % |
| `human_P01_sitting_fidgeting_1.5-3m` | human | sitting with movement | P01 | 1.9 | 19.0 | 150 | 99.8 % |
| `human_P01_sitting_fidgeting_2m` | human | sitting with movement | P01 | 2.1 | 19.0 | 198 | 99.9 % |
| `human_P01_lying_still_2m` | human | lying still | P01 | 3.4 | 19.0 | 76 | 58.8 % |
| `human_P01_moving_across_grid` | human | moving across a grid | P01 | 2.2 | 19.0 | 133 | 99.5 % |
| `human_P01_walking_slowly` | human | walking slowly | P01 | 1.9 | 19.0 | 132 | 99.8 % |
| `human_P01_walking_left_to_right` | human | walking left to right | P01 | 2.2 | 19.0 | 132 | 97.8 % |
| `human_P01_walking_diagonal` | human | walking diagonally | P01 | 1.7 | 19.0 | 131 | 95.8 % |
| `human_P01_walking_random_slow` | human | random walk, slow | P01 | 2.1 | 19.0 | 132 | 93.2 % |
| `human_P01_walking_random_fast` | human | random walk, fast | P01 | 2.3 | 19.0 | 127 | 93.1 % |
| `human_P01_walking_3.5m` | human | walking at about 3.5 m | P01 | 3.5 | 19.0 | 156 | 99.8 % |
| `human_P02_standing_still_2m` | human | standing still | **P02** | 2.4 | 19.0 | 197 | 99.9 % |
| ~~`human_P01_wait_then_leave`~~ | – | excluded (no annotations) | P01 | – | 19.0 | 129 | – |

\* The empty room is mostly "no target" inside 6 m. The sensor still reports the fixed reflector at about 7.4 m, which the range gate removes.

The "frames with a detection" column is measured after the 6 m range gate and after the first 5 warm-up frames are dropped.

**Totals:** 17 recordings with a human present (16 for P01 and 1 for P02), 6 with non-living motion (3 fan, 2 cloth, 1 pendulum), and 1 empty room.

Recording names follow `human_<person>_<activity>_<distance>` or `nonhuman_<object>_<detail>_<distance>`. The `distance_m` column in `sessions.csv` is the **median measured range** from the sensor, not the distance that was planned (for example, "lying_still_2m" actually measured 3.4 m).

---

## 4. Pipeline

```
RadarData_*.dat ──► ld2450_convert.py ──► data/processed/<session>.csv   (one row per frame × target)
                                              │
                   train_evaluate.py ◄────────┘
                     1. one track per frame (6 m gate, nearest to previous position)
                     2. 5 s windows, 1 s step
                     3. 12 features per window
                     4. rule stage:  no_detection │ clutter_rule │ classify
                     5. Random Forest (classify windows only)
                     6. causal smoothing: majority of last 5 decisions
                     7. leave-one-group-out evaluation  ──► results/
                     8. final model on all data          ──► results/model.joblib ──► live_demo.py
```

### 4.1 Conversion

[`ld2450_convert.py`](ld2450_convert.py) searches for frame headers, checks the `55 CC` tail, and skips corrupt frames. It decodes the three target slots and writes one CSV row per (frame, target), plus one row for each empty frame, so gaps are preserved.

Each row has these columns: `t_ms, frame_id, target_id, n_targets, x_mm, y_mm, v_cms, res_mm, range_mm = √(x² + y²), az_deg = atan2(x, y)`, together with the session metadata. [`build_dataset.py`](build_dataset.py) runs the converter on every recording listed in `data/sessions.csv`.

### 4.2 Track extraction

For each frame:
* drop the first 5 warm-up frames;
* drop targets beyond **6,000 mm**;
* if several targets remain, keep the one **nearest the previous position**.

Frames with no target are kept as `NaN`. They are not deleted, so the windows stay aligned to real time.

### 4.3 Rule stage (before the classifier)

| Rule | Condition | Decision |
|---|---|---|
| No detection | fewer than **60 %** of the window's frames have a target | `no_detection` (no human) |
| Static clutter | fewer than **5 %** of frames have non-zero Doppler, **and** either (a) the target has been frozen (within 10 mm, v = 0) for **more than 90 s**, or (b) its median position is within **300 mm** of a clutter-map point | `clutter_rule` (no human) |
| Otherwise | – | sent to the classifier |

**Clutter map:** The first **60 s** of the empty-room recording are rounded to a 10 cm grid. Any still cell that holds at least 20 % of the detections becomes a clutter point. In this room that gave a single point at (−2.7 m, 6.9 m). The live demo can build a new clutter map with `--calibrate N`.

The 90 s limit is deliberately long. The LD2450's tracker can "freeze" on a person who is sitting still for up to about 55 s, and a shorter limit would delete real people. In the evaluation, **0.0 % of human windows** were removed by the clutter rule.

### 4.4 Windowing

| Parameter | Value |
|---|---|
| Window length | **5.0 s** (about 95 frames at 19 Hz). This is long enough to see "Doppler but no displacement". |
| Step | **1.0 s** (one decision per second) |
| Minimum valid points | 10 per window, after removing stray points |
| Stray-point rejection | points more than **1,000 mm** from the window's median position |
| Smoothing | **causal** majority vote over the last **5** windows (uses only past data, so it can run in real time) |

---

## 5. Model and training parameters

### 5.1 Input features (12)

Notation: within a window, `r` = range, `az` = azimuth, `v` = Doppler speed (converted from cm/s to mm/s), `hz` = the recording's frame rate, and `dur` = window length in seconds.

The design rule was: **no absolute position and nothing whose size depends on distance**. Lateral jitter in mm grows with range, so lateral movement is measured as an angle instead.

| # | Feature | How it is computed | What it captures | Importance |
|---|---|---|---|---|
| 1 | `doppler_excess` | log(1 + Doppler path ÷ (actual radial path + 1)), where Doppler path = Σ\|v\|/hz and radial path = Σ\|Δr\| | Doppler shows motion, but the target does not actually travel. This is the signature of a fan or pendulum. | **0.234** |
| 2 | `sign_flip_rate` | share of consecutive non-zero Doppler samples whose sign changes | back-and-forth (oscillating) motion | **0.165** |
| 3 | `moving_frac` | share of frames with v ≠ 0 | how constantly the target is moving | **0.121** |
| 4 | `radial_spread_mm` | std(r) | spread in range. Range resolution does not depend on distance. | **0.116** |
| 5 | `v_std` | std(v) | how much the speed varies | 0.076 |
| 6 | `v_absmean` | mean(\|v\|) | typical speed | 0.076 |
| 7 | `net_vs_doppler` | log(1 + \|r_end − r_start\| ÷ (\|Σv\|/hz + 1)) | whether the target "goes somewhere" | 0.060 |
| 8 | `radial_speed_mm_s` | Σ\|Δr\| ÷ dur | radial distance actually covered per second | 0.059 |
| 9 | `az_spread_deg` | std(az) | lateral movement as an angle (does not depend on range) | 0.044 |
| 10 | `v_r_corr` | Pearson correlation of v[1:] with Δr | whether the Doppler agrees with the measured range change | 0.043 |
| 11 | `jump_frac` | share of points rejected as stray (> 1 m from the median) | tracker glitches | 0.006 |
| 12 | `coverage` | share of frames in the window with a target | detection stability | 0.000 |

Importances are the Gini importances of the final model (all features sum to 1).

**Median feature values (windows that reached the classifier):**

| Feature | Human | Non-human |
|---|---|---|
| `doppler_excess` | 0.90 | **1.55** |
| `sign_flip_rate` | 0.04 | **0.22** |
| `moving_frac` | 0.57 | 0.81 |
| `radial_spread_mm` | **77.9** | 20.5 |
| `az_spread_deg` | **2.10** | 0.73 |
| `radial_speed_mm_s` | **115.7** | 47.4 |
| `net_vs_doppler` | **0.46** | 0.14 |
| `v_r_corr` | 0.14 | 0.01 |

In plain terms: fans, pendulums and cloth produce **more Doppler with more sign flips but cover less distance**. People wander, so their range changes and the Doppler matches that change.

### 5.2 Classifier hyperparameters

`sklearn.ensemble.RandomForestClassifier` (scikit-learn 1.7.2):

| Hyperparameter | Value | Reason |
|---|---|---|
| `n_estimators` | **200** | stable averaged votes |
| `max_depth` | **6** | shallow trees, to limit overfitting on a small dataset |
| `min_samples_leaf` | **10** | no leaf is fitted to a few windows |
| `max_features` | `sqrt` (≈ 3 of 12 per split) | default; makes the trees less alike |
| `class_weight` | `balanced` | there are 2.6× more human windows than non-human ones |
| `criterion` | `gini` | default |
| `bootstrap` | `True` | default |
| `random_state` | 42 | reproducible |

### 5.3 Size of the trained model (`results/model.joblib`)

| Quantity | Value |
|---|---|
| Input features | 12 |
| Trees | 200, each grown to the full depth of 6 |
| Total nodes | **11,154** (mean 55.8 per tree) |
| Split nodes (each stores a feature index and a threshold) | **5,477** |
| Leaves (each stores class proportions) | **5,677** |
| File size | about 0.95 MB |

A Random Forest has no weights trained by gradient descent. Its learned parameters are the split thresholds and the leaf values listed above.

### 5.4 Training data

| Quantity | Value |
|---|---|
| Recordings | 23 |
| Radar frames | 63,244 (about 57.9 min) |
| Evaluated windows (5 s, 1 s step) | **3,304**: 2,265 human and 1,039 no-human |
| … removed by the rule stage (`no_detection`) | 256 (60 human, 196 no-human, mostly the empty room) |
| … sent to the classifier | **3,048**: 2,205 human and 843 non-human |
| Final model trained on | all 3,048 classifier windows |

---

## 6. Results

### 6.1 Evaluation protocol

Every number below is measured on **recordings the model never saw during training**:

* **Leave-one-recording-out (main result):** for each of the 23 recordings, train on the other 22 and test on that one.
* **Leave-one-person-out:** hold out every recording of a person. Only human recordings can be tested, because the non-human recordings have no person.
* **Leave-one-object-out:** hold out every recording of an object type (fan, cloth or pendulum). This tests object types the model has never seen.

Two sanity checks are reported with every run:
* a **range-only baseline**: the same Random Forest trained on the median range alone. If this is high, the classes can be separated by distance alone, which is a weakness of the dataset.
* the **old within-recording 70/30 time split**, to show how much the leaky split inflated the score.

### 6.2 Main result: leave-one-recording-out

| Metric | Value |
|---|---|
| **Balanced accuracy, end to end, smoothed** | **0.784** |
| Balanced accuracy, end to end, raw windows | 0.783 |
| Accuracy | 0.836 |
| Classifier alone (human vs moving non-human) | 0.754 |
| Range-only baseline | 0.846 ⚠ |
| Within-recording 70/30 split (leaky, not a valid result) | 0.939 |

| Class | Precision | Recall | F1 | Windows |
|---|---|---|---|---|
| Human | 0.850 | **0.923** | 0.885 | 2,265 |
| No human | 0.793 | 0.646 | 0.712 | 1,039 |

Confusion matrix (smoothed decisions; rows are the truth, columns are the decision):

| | → human | → no human |
|---|---|---|
| **human** | 2,090 | 175 |
| **no human** | 368 | 671 |

![confusion matrix](results/by_session/confusion_matrix.png)

### 6.3 Per-recording accuracy (each recording held out)

| Recording | Accuracy (smoothed) | False alarms per min | Time wrongly shown as "human" |
|---|---|---|---|
| empty_room | **1.000** | 0.00 | 0 % |
| fan speed 1 | 0.673 | 2.28 | 32.7 % |
| fan speed 3 | **1.000** | 0.00 | 0 % |
| fan speed 4 | 0.018 ✗ | 0.35 | 98.2 % |
| cloth a | **1.000** | 0.00 | 0 % |
| cloth b | 0.781 | 1.85 | 21.9 % |
| pendulum | 0.008 ✗ | 0.45 | 99.2 % |
| P01 standing still (3 recordings) | 1.000 / 1.000 / 0.957 | – | – |
| P01 sitting still (2) | 0.972 / 0.928 | – | – |
| P01 sitting with movement (2) | 0.800 / 0.756 | – | – |
| P01 lying still | 0.493 ✗ | – | – |
| P01 walking (7 recordings) | 0.841 – 1.000 | – | – |
| **P02 standing still (person not seen in training)** | **1.000** | – | – |

![per-session accuracy](results/by_session/per_session_accuracy.png)

Why the three recordings marked ✗ fail:
* **Pendulum:** this is the only pendulum recording. When it is held out, the model has never seen a pendulum, so this is really an unseen-object test.
* **Fan speed 4:** almost every window is classified as human, even though the other two fan speeds are in training. The recording also contains stray detections around 1.9 m (noted in `sessions.csv`).
* **Lying still:** the sensor itself loses the person in about 41 % of frames, so about half the windows end up as "no detection".

### 6.4 Generalisation tests

| Held out | Balanced accuracy (end to end) | Classifier alone | Range-only | Comment |
|---|---|---|---|---|
| Each **recording** | **0.784** | 0.754 | 0.846 | main result |
| Each **person** | 0.587* | 0.620 | 0.724 | *human windows only. P02 → 1.000 (193 windows), P01 → 0.549 (2,072 windows; training without P01 leaves only one human recording). |
| Each **object type** | 0.284* | 0.114 | 0.310 | *non-human windows only. Object types the model has not seen are mostly called "human". |

![feature importances](results/by_session/feature_importances.png)

---

## 7. Results history: why 92 % became 78 %

| Version | Date | Evaluation | Balanced accuracy | Range-only baseline | Change |
|---|---|---|---|---|---|
| v1 | Nov 2026 | **70/30 time split inside each recording** | 0.898 (accuracy 0.923) | – | first model: 2 s windows, 12 features including absolute jitter in mm |
| v2 | Nov 2026 | leave-one-recording-out | 0.766 | **0.985** | honest split; all non-human data was at 4.2 m, so range alone could separate the classes |
| v3 | 29 Nov | leave-one-recording-out | 0.699 | 0.931 | added pendulum and cloth at 1.5 m and P01 at 3.5 m |
| v4 | 30 Nov | leave-one-recording-out | 0.791 | 0.845 | added second cloth recording, P01 fidgeting and P02 |
| **current** | 30 Nov | leave-one-recording-out | **0.784** | 0.846 | final model; v4 retrained with the current code |

v1's split let the model see the first 70 % of a recording and test on the last 30 % of the **same** recording. Neighbouring windows are almost identical, so that score measures memory rather than generalisation. With the same features, that split still gives 0.939 today. The archived runs are in `results/archive/`.

---

## 8. Limitations

* **Distance is still a shortcut.** The range-only baseline (0.846) is **higher** than the full model (0.784). The non-human objects were only ever at 1.5 m or 4.2 m, so their distance still gives the class away. Fixing this needs objects at 2–3 m and people at about 4 m.
* **Very little variety.** There are 2 people (P01 has 16 of the 17 human recordings), 3 object types (pendulum: 1 recording), and **one room with one sensor position**. The model does not reliably recognise object types it has not seen (0.284).
* **People lying still** are partly lost by the sensor's own tracker. No classifier can recover frames the sensor never reports.
* **Single-target assumption.** Only the track nearest the previous position is classified. If a person and a fan are both in view, only one of them is analysed.
* **Frame rate is estimated** from file timestamps (§1.3), not measured from per-frame times.
* **No position ground truth.** Localisation accuracy was not measured (the converter's `--gt-x/--gt-y` option exists but was not used).

The planned fixes are in [`RECORDING_CHECKLIST.md`](RECORDING_CHECKLIST.md).

---

## 9. Repository layout

```
data/raw/<session_id>/      original recordings from the HLK tool (RadarData_1.dat + FILE_Radar_Config.ini)
data/sessions.csv           one row per recording: label, object, activity, person, measured distance, Hz, date, notes
data/processed/             converted CSVs (created by build_dataset.py; can be regenerated)
ld2450_convert.py           parses the radar's binary frames into CSV (one recording)
build_dataset.py            STEP 1: converts every recording in sessions.csv
train_evaluate.py           STEP 2: track, windows, features, rules, model, all evaluations
live_demo.py                real-time demo (live sensor or replay)
results/by_session/         MAIN RESULT: each recording held out in turn
results/by_participant/     each person held out
results/by_object/          each object type held out
results/model.joblib        final model + clutter map + config, used by live_demo.py
results/summary.json        the three evaluations side by side
results/archive/            earlier runs, including the original 92 % (leaky split) result
RECORDING_CHECKLIST.md      what was recorded, what is missing, and why
```

Each `results/by_*/` folder contains `classification_report.txt`, `summary.json`, `per_session_results.csv`, `window_predictions.csv` (one row per window, with features and decisions), `confusion_matrix.png`, `feature_importances.png` and `per_session_accuracy.png`.

---

## 10. Reproduce

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python build_dataset.py      # data/raw -> data/processed
python train_evaluate.py     # all three evaluations + results/model.joblib (about 1 min)
```

To add a recording: copy the HLK tool's folder to `data/raw/<session_id>/`, add a row to `data/sessions.csv` (leave `hz` blank to estimate it from the timestamps), and run the two commands again.

---

## 11. Live demo

Hardware: HLK-LD2450 → CP210x USB-UART adapter (5 V, GND, TX → RX, RX → TX) → PC.

```bash
python live_demo.py --list-ports                 # find the port (COM3 here)
python live_demo.py --port COM3 --calibrate 20   # keep the room EMPTY for the first 20 s
```

**Close the HLK PC tool first.** Only one program can use the serial port.

The window shows the ±60° field of view, the target's trail, and one of these states:
* **HUMAN PRESENT** (green)
* **NON-LIVING MOTION** (orange)
* **STATIC CLUTTER** or **NO TARGET** (grey)

It also shows `p(human)` and the two most important features. Press Ctrl+C to print the share of time spent in each decision.

**Replay mode** (no sensor needed). The model is retrained without the recording being replayed, so the replay is a fair test:

```bash
python live_demo.py --replay data/raw/human_P02_standing_still_2m
python live_demo.py --replay data/raw/nonhuman_ceiling_fan_speed3_4.2m
python live_demo.py --replay data/raw/human_P01_walking_slowly --speed 3
```

Options: `--no-plot` for terminal output only, `--log decisions.csv` to save every decision, `--seen-model` to replay with the final model instead.

---

## 12. References

Only papers that bear directly on a choice made in this project are listed. Each entry says which part of the work it supports.

**FMCW radar and micro-Doppler (§1, §5.1)**

1. A. G. Stove, "Linear FMCW radar techniques," *IEE Proceedings F – Radar and Signal Processing*, vol. 139, no. 5, pp. 343–350, 1992.
   The FMCW principle the LD2450 uses, including the range resolution ΔR = c / (2B) in §1.2.
2. V. C. Chen, F. Li, S.-S. Ho and H. Wechsler, "Micro-Doppler effect in radar: phenomenon, model, and simulation study," *IEEE Transactions on Aerospace and Electronic Systems*, vol. 42, no. 1, pp. 2–21, 2006.
   Rotating and vibrating parts (fan blades, a pendulum) produce Doppler without moving the body as a whole. This is the physical basis for `doppler_excess` and `sign_flip_rate`.
3. Y. Kim and H. Ling, "Human activity classification based on micro-Doppler signatures using a support vector machine," *IEEE Transactions on Geoscience and Remote Sensing*, vol. 47, no. 5, pp. 1328–1337, 2009.
   Hand-crafted Doppler features fed to a classical classifier, the same approach as this project's feature + Random Forest design.
4. S. Z. Gurbuz and M. G. Amin, "Radar-based human-motion recognition with deep learning: Promising applications for indoor monitoring," *IEEE Signal Processing Magazine*, vol. 36, no. 4, pp. 16–28, 2019.
   Survey of indoor human-motion recognition with radar; places the hand-crafted-feature approach used here alongside deep-learning alternatives.

**Human presence vs. non-human motion with low-cost FMCW radar (§2, §6, §8)**

5. S. M. Kahya, M. S. Yavuz and E. Steinbach, "HOOD: Real-Time Human Presence and Out-of-Distribution Detection Using FMCW Radar," arXiv:2308.02396, 2023 (v2 2024).
   The same problem: non-human "disturbers" cause false human detections on a low-cost FMCW radar. HOOD frames them as out-of-distribution, which relates to this project's poor result on unseen object types (§6.4).
6. H. Trinh and G. Shaker, "Lightweight Range–Angle Imaging Based Algorithm for Quasi-Static Human Detection on Low-Cost FMCW Radar," arXiv:2602.14001, 2026.
   Sitting and lying people give very weak Doppler and are hard to detect. This matches the `lying_still` failure in §6.3 and the limitation in §8.

**Tracking (§4.2)**

7. Y. Bar-Shalom and T. E. Fortmann, *Tracking and Data Association*. Academic Press, 1988.
   Nearest-neighbour data association, the rule used to keep one track per frame.

**Classifier (§5)**

8. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, 2001.
   The classifier and its Gini feature importances (§5.1, §5.2).

**Evaluation and data leakage (§6, §7)**

9. S. Kaufman, S. Rosset, C. Perlich and O. Stitelman, "Leakage in data mining: Formulation, detection, and avoidance," *ACM Transactions on Knowledge Discovery from Data*, vol. 6, no. 4, art. 15, 2012.
   Defines the kind of leakage that inflated v1 to 92 % (§7).
10. S. Saeb, L. Lonini, A. Jayaraman, D. C. Mohr and K. P. Kording, "The need to approximate the use-case in clinical machine learning," *GigaScience*, vol. 6, no. 5, 2017.
    Shows that record-wise splits overestimate accuracy compared with subject-wise splits. This motivates leave-one-recording-out and leave-one-person-out evaluation (§6.1).
11. K. H. Brodersen, C. S. Ong, K. E. Stephan and J. M. Buhmann, "The balanced accuracy and its posterior distribution," in *Proc. 20th International Conference on Pattern Recognition (ICPR)*, 2010, pp. 3121–3124.
    Why balanced accuracy is the headline metric when classes are imbalanced (2.6× more human windows).
