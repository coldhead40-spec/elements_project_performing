# Elements — interactive painting (TouchDesigner + MediaPipe)

A visitor stands in front of a painting of *The Allegory of the Four Elements*. A shadow (avatar) shows a pose,
and the visitor has to imitate it. When the pose is matched, the animation of that element is revealed, then the
next shadow appears. The fixed order is **fire → air → water → earth**.

```
 camera ──► MediaPipe Pose ──► pose matching ──► OSC / UDP :9000 ──► TouchDesigner
            (python, .venv)     (main_poses.py)                       oscin1 ► experience_logic ► output
```

Two separate processes: the Python engine analyses the camera, TouchDesigner shows the experience. They talk over OSC,
so a crash in the analysis never freezes the render.

## Project layout

```
project/
├── engine/                      # shared modules (config, osc, pose_source, features, elements, ...)
├── main_poses.py                # camera engine for the POSE experience (current)
├── main_simple.py               # camera engine for the MOVEMENT-quality (Laban) experience (alternative)
├── pose_match.py                # pose matching used by main_poses.py
├── list_cameras.py              # prints the available camera numbers
├── requirements.txt
├── setup.bat / setup.sh         # create .venv + install requirements + download the model
├── pose_landmarker_lite.task    # MediaPipe model (downloaded by the setup script)
├── poses.json                   # optional: your recorded poses (created with keys 1-4)
└── touchdesigner/
    ├── experience_setup_poses.py    # paste into TouchDesigner (pose experience, text only at the start)
    └── experience_setup.py          # paste into TouchDesigner (movement experience)
```

## 1. Setup (once)

You need **Python 3.10 – 3.12** (MediaPipe wheels are most reliable there). Then, from the project folder:

**Windows** — double-click `setup.bat`, or in a terminal:

```bat
setup.bat
```

**macOS / Linux**

```bash
bash setup.sh
```

Both scripts create a virtual environment in `.venv`, install `requirements.txt` into it and download
`pose_landmarker_lite.task`. To do the same by hand:

```bat
:: Windows
py -3 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
curl -L -o pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
curl -L -o pose_landmarker_lite.task https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
```

> **pyEyesWeb is optional.** If it is not installed, the engine uses a built-in numpy fallback and prints
> `numpy-fallback` at start-up. To try the library: `pip install pyeyesweb` (its API is still changing).

## 2. Run the engine

Activate the venv first (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` elsewhere), or call
`.venv\Scripts\python` directly.

```bash
python list_cameras.py                              # find the camera numbers
python main_poses.py --camera 1 --backend msmf      # DroidCam (needs msmf)
python main_poses.py --camera 0                     # USB webcam
python main_poses.py --sim cycle                    # no camera: a fake visitor cycles through the poses
```

Keys in the preview window: `q` quit · `1` `2` `3` `4` record the pose you are standing in as
**water / earth / air / fire** (hold it about 2 s; saved to `poses.json`; delete the file to return to the defaults).

Useful options: `--tol 1.4` (tolerance: higher = more forgiving, 1.0 = strict), `--no-preview`.

**Run only one engine at a time** (`main_poses.py` *or* `main_simple.py`): both send `present` to port 9000.
Use a camera that TouchDesigner's *Video Device In* is not using.

OSC channels sent every frame to port **9000** by `main_poses.py`: `present`, `full_body`, `steady`, `balance`,
`match_water`, `match_earth`, `match_air`, `match_fire` (0–1) and `best`.

## 3. TouchDesigner

1. Open the project and check that **`oscin1`** (OSC In CHOP) has *Network Port* `9000` and no error badge.
   After starting the engine it should list channels such as `match_fire`.
2. Create a **Text DAT**, paste `touchdesigner/experience_setup_poses.py` into it and **Run Script once**.
   It creates `experience_logic` (an Execute DAT) which runs the experience every frame.
   Run the script again after any edit.
3. The script expects these nodes in the same network:

   | Node | Role |
   |---|---|
   | `oscin1` | OSC input from Python |
   | `text1` | intro text |
   | `experience_switch` | input 0 `cross2` (painting), 1 `over_question` (text), 2 `over_guide` (avatar), 3 `comp1` (element animations) |
   | `switch_avatar` | picks the avatar: 0 fire, 1 air, 2 water, 3 earth |
   | `avatar_fire/air/water/earth` | avatar clips (Movie File In) |
   | `fire`, `air`, `water`, `earth` | element animations (Movie File In) |
   | `level1`…`level4` | opacity of each animation: fire, air, water, earth |

   All node names and the order are set in one block at the top of `experience_setup_poses.py`
   (`ORDER`, `LEVELS`, `MOVIES`, `AVATARS`, `AVATAR_INDEX`) and in `SWITCH_INDEX` inside the logic.

### How the experience runs

1. **Painting** — waits until someone is in view.
2. **Intro text** — a short text (`INTRO_TEXT`) for a few seconds.
3. **Avatar** — the shadow of the current element is shown. No text.
4. The visitor strikes the pose. When `match_<element>` stays at **70 % or more for 1.5 s**, the element is unlocked.
5. **Element animation** plays and fades, then the next avatar appears (fire → air → water → earth).
6. After earth the experience returns to the painting and re-arms once the space has been empty for 2 s.

If the visitor leaves for 5 s, or stays 90 s on one avatar without success, it resets to the painting.

### Tuning (top of the logic block)

| Setting | Default | Meaning |
|---|---|---|
| `PASS_SCORE` | 0.70 | match needed to count as correct |
| `HOLD_TIME` | 1.5 s | how long the pose must be held |
| `INTRO_TEXT`, `INTRO_TIME` | — / 4 s | intro text and how long it stays |
| `REWARD_TIME` | 10 s | how long the element animation plays |
| `GUIDE_TIMEOUT` | 90 s | give up on one avatar (0 = never) |
| `LEAVE_AFTER` | 5 s | absence before resetting |

Test without a camera: `op('experience_logic').module.skip()` in a Textport unlocks the current element.

### Movement-quality version (alternative)

`main_simple.py` + `touchdesigner/experience_setup.py` judge *how* the visitor moves (Laban weight / time / space / flow)
instead of static poses. It sends `fire`, `air`, `water`, `earth` and `activity`. Do not mix it with the pose scripts.

## 4. Troubleshooting

| Problem | Fix |
|---|---|
| `oscin1`: *Unable to bind to port … address already in use* | Another program or second TouchDesigner instance holds port 9000. `netstat -ano \| findstr :9000`, then `tasklist /FI "PID eq <pid>"`. Close it, or use another port in `oscin1` **and** in `OSC_PORT` in the Python script. |
| `oscin1` shows 0 channels | The engine is not running, or the port differs. Check the console output of `main_poses.py`. |
| `No frames from camera N` | Another program (often TouchDesigner's Video Device In) is using it, or the number is wrong. Run `list_cameras.py`. |
| DroidCam does not open | Use `--backend msmf`. |
| `Model not found` | Run the setup script again, or download `pose_landmarker_lite.task` next to `main_poses.py`. |
| `pip install mediapipe` fails | Your Python is probably too new or too old. Use 3.10 – 3.12. |
| Preview says "step back: legs not visible" | The camera must see the whole body; move back or tilt the camera. |
| Pose is never recognised | Record the poses with keys 1–4 while copying the avatar, or raise `--tol`. |
| Avatar not visible | Check `SWITCH_INDEX` against the input order of `experience_switch` and `AVATAR_INDEX` against `switch_avatar`. |
