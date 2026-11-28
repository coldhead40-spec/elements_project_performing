# Elements × Laban — interactive painting (TouchDesigner + MediaPipe + pyEyesWeb)

A visitor stands in front of a black-and-white painting. Their **movement quality** (not just
where they are) decides which element of *The Allegory of the Four Elements* is revealed under
their hands: air, earth, fire or water.

```
 webcam ──► MediaPipe Pose ──► One-Euro filter ──► Layer 1-3 features ──► Laban effort ──► element weights
            (pose_source.py)    (filters.py)         (features.py,         (features.py)    (elements.py)
                                                      smoothness.py)                              │
                                                                                                  ▼  OSC/UDP :9000  (osc.py)
                                      TouchDesigner:  OSC In CHOP ─► stamp.glsl (feedback mask) ─► reveal.glsl ─► output
```

**Why an external Python process (not MediaPipe inside TouchDesigner)?** TD ships its own Python;
installing mediapipe/scipy/pyeyesweb there is fragile and a crash in analysis would freeze your
render. Two processes talking OSC is the standard, robust pattern, and the same engine can be
swapped for another front-end later.

## 1. Run the Python engine

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# one-time: pose model (put it next to main.py)
curl -O https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task

python main.py --sim cycle --realtime      # NO camera: fake dancer cycles fire/water/air/earth -> drives TD
python main.py --preview                   # webcam (stand still for the first 3 s = jitter calibration)
python tests/test_pipeline.py              # sanity tests
```
At start-up it prints `smoothness backend: pyeyesweb` or `numpy-fallback` (see §4).

## 2. Layers of the brief → code

| Brief | Where | What is computed (units: torso lengths, so distance-to-camera independent) |
|---|---|---|
| Layer 1 position, trajectory | `features.py` | `lw_x lw_y rw_x rw_y` (hands, screen space 0‥1), `com_x com_y`, `extent` (reach), `level` (hand height) |
| Layer 2 velocity, acceleration, QoM | `features.py` | Savitzky–Golay velocity/acceleration (raw finite differences are noise), `qom`, `speed`, `activity` (QoM above learned jitter floor) |
| Layer 3 fluidity | `smoothness.py` | SPARC of lead-wrist speed → `fluidity` (pyEyesWeb `Smoothness`, numpy fallback) |
| Layer 3 impulsivity | `features.py` | abruptness: p95 \|d speed/dt\| ÷ p95 speed, log-scaled → `impulsivity` |
| Layer 3 repetitivity | `features.py` | first autocorrelation peak of the wrist **velocity vector** over 6 s → `repetitivity` |
| Layer 4 (shown by installation) | `elements.py` → TD | Laban **Weight, Time, Space, Flow** + repetitivity → soft membership `air earth fire water` |

Laban mapping used (0 ‥ 1): **Weight** light→strong ← log RMS acceleration (+ grounded stance if ankles visible) ·
**Time** sustained→sudden ← impulsivity · **Space** indirect→direct ← path straightness · **Flow** free→bound ← 1 − fluidity.

### Honest caveats about this mapping
* A 2-D skeleton measures **kinematics**, not **intention**. Laban *Weight* (force) and *Flow* (restraint) are
  only proxied. Slow “pressing” has low acceleration even though it is “strong”; that is why Earth leans on Space + stance.
* The default element prototypes in `elements.py` are a **hypothesis** (air≈float, earth≈press, fire≈slash/punch,
  water≈wring/wave). **Calibrate them on real bodies** — this is the single most important step:
  ```bash
  python main.py --preview --calibrate fire     # perform FIRE quality for 20 s; repeat for air, earth, water
  ```
  → writes `prototypes.json`, which overrides the defaults. Better still: have a trained dancer/Laban-literate
  person do the calibration, and keep the prototypes they agree represent each element.

## 3. TouchDesigner network (built from memory of the TD UI — verify parameter names in your build)

0. `./touchdesigner/convert_clips.sh` → `air.mov earth.mov fire.mov water.mov base_frame.png`.
1. **OSC In CHOP** `oscin` — Network Port `9000`. Channels appear as `air, earth, fire, water, activity, rw_x …`.
   (Every value is sent on its own flat address in one bundle per frame, so they stay in sync.)
2. **Movie File In TOP** ×4 (`air earth fire water`, Play on, Loop) + **Movie File In TOP** `base` (the painting)
   → **HSV Adjust TOP** (Saturation 0) → **Level TOP** (Brightness ≈ 0.55, keeps it “barely any features”).
3. **GLSL TOP** `stamp` — paste `stamp.glsl`. Resolution = clip resolution (1344×768).
   Add a **Feedback TOP** `fb`: input = a black **Constant TOP**, *Target TOP* = `stamp`; wire `fb` → `stamp` input 0.
   Vectors page of `stamp`:
   * `uWeights` = `op('oscin')['air']`, `['earth']`, `['fire']`, `['water']`
   * `uHands`   = `op('oscin')['lw_x']`, `['lw_y']`, `['rw_x']`, `['rw_y']`
   * `uBrush`   = `0.06 + 0.10*op('oscin')['speed']` , `0.985`   (faster movement → bigger brush)
4. **GLSL TOP** `reveal` — paste `reveal.glsl`. Inputs in this order: `base, air, earth, fire, water, stamp`. → **Out TOP** / Window COMP.
5. Optional, from the brief:
   * **Shadow guide:** a **Cross TOP** that fades the recorded silhouette video in when `oscin['present']` is 0 or
     `activity` has been ~0 for 5 s (the “black silhouette shows how to move”).
   * **Scrub instead of loop:** switch each clip to *Play off* and set its `Index` to `int(op('oscin')['fire']*124)`
     (5.2 s × 24 fps ≈ 125 frames) so the element develops as the quality is sustained.
   * `repetitivity` → drive a ripple/speed multiplier; `dominant` (0 air, 1 earth, 2 fire, 3 water, −1 none) → a label or sound.

## 4. pyEyesWeb — read this before relying on it
* Its own PyPI page warns the library is **being refactored with breaking API changes**, and its docs show two different
  `SlidingWindow(...)` signatures (`n_columns=` vs `n_signals=, n_dims=`) and different return types (dict vs object).
* `engine/smoothness.py` therefore probes whatever version you installed with a synthetic signal and silently falls back to a
  built-in SPARC if anything differs. **If you see `numpy-fallback`, pyEyesWeb was not used** — open its docs, adjust the
  adapter (it is ~40 lines), and check `help(pyeyesweb)` for other descriptors (the docs list *lightness* under mid-level)
  that could replace the Weight proxy.
* If you want pyEyesWeb to be demonstrably part of the work for the course, this adapter is the place to extend.

## 5. Tune in this order
1. Camera framing/light, then the 3 s stand-still calibration (`still_calib_s`) so `activity` is ~0 at rest.
2. `--calibrate` all four elements (prototypes).
3. `acc_lo/acc_hi`, `abrupt_lo/abrupt_hi`, `sparc_bad/sparc_good` in `config.py` (print `sparc`, `time` etc. in the console and watch the ranges for real movers).
4. `attack_s/release_s` (how quickly an element appears/fades) and `softmax_temp` (how decisive the element choice is).

## 6. What has and has not been tested
**Tested here (simulated skeleton, no camera):** feature pipeline, element separation at 3 jitter levels, stillness silence, calibration
file flow, OSC encoding over a real UDP socket (25 channels/frame), regression tests in `tests/`.
**Not tested (no camera, no network, no TouchDesigner in the build environment):** live MediaPipe capture (API names were checked against
mediapipe 0.10.33), the real pyEyesWeb package, and the GLSL shaders / TD wiring. Expect to fix small parameter-name issues there.
The simulator was written by me, so passing tests prove the plumbing and that the features are discriminative *for those kinematics* —
not that they match real dancers.
