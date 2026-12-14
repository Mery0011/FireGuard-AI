# FireGuard-AI

An immediately runnable **OpenCV-only** camera demo that highlights visual
regions resembling flame. It accepts a webcam, video file, or RTSP stream,
draws candidate boxes, requires persistent detections before alerting, limits
repeated alerts, records JSONL events, and can save alert snapshots.

An optional YOLO training/inference path is included separately for teams that
later obtain a properly labelled fire/smoke dataset.

## Safety limitations

This is an experimental visual aid, **not a certified fire alarm or life-safety
system**. The OpenCV demo uses colour and shape heuristics; it cannot reliably
detect smoke. Sunsets, lamps, orange clothing, reflections, and welding can
cause false alarms. Darkness, distance, occlusion, dirty lenses, and stream
failure can hide real fires. The displayed candidate strength is not a learned
probability.

Keep certified smoke/heat detectors, alarms, suppression systems, evacuation
procedures, and emergency services in place. Never light a fire to test this
software. Use safe recorded footage and consult local fire-safety professionals.

No trained fire/smoke weights are included. The project intentionally does not
fabricate `models/best.pt` or claim that a generic YOLO checkpoint detects fire.

## Layout

```text
FireGuard-AI/
├── config.yaml                OpenCV, video, model, and alert settings
├── main.py                    OpenCV-only camera/video/RTSP demo
├── yolo_main.py               Optional trained-model monitor
├── train.py                   Optional Ultralytics training command
├── dataset/data.yaml          Dataset layout template
├── models/README.md           Where genuine trained weights go
├── src/fireguard/             Video, detectors, alerts, and temporal logic
├── tests/                     Offline unit tests
├── requirements.txt           OpenCV demo dependencies
└── requirements-yolo.txt      Optional model dependencies
```

## 1. Install the OpenCV demo

Python 3.10-3.12 is recommended. From this folder:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 2. Run with a camera or video

Default webcam:

```bash
python main.py
```

Another webcam or a video file:

```bash
python main.py --source 1
python main.py --source /absolute/path/to/video.mp4
```

RTSP camera (using an environment variable keeps credentials out of the file):

```bash
export FIREGUARD_SOURCE='rtsp://USER:PASSWORD@CAMERA_HOST:554/stream'
python main.py
```

For a machine without a display:

```bash
python main.py --headless
```

Press `q` or Escape to close the window. The demo labels warm regions as
`FIRE-CANDIDATE`. Tune `opencv.min_area`, HSV limits, and the warm-pixel ratio
in `config.yaml` for each camera and lighting environment. The default
`opencv.reject_skin_tones` filter removes common YCrCb skin colours from the
candidate mask, which reduces false alarms caused by warm light on faces. Its
limits are camera-dependent and must be validated on representative footage.

Confirmed alerts are appended to `events/alerts.jsonl`; snapshots are stored
in `events/`. Do not commit RTSP credentials or event images.

## Temporal alert behavior

- A candidate first enters `CHECKING`.
- An alert requires at least `min_positive_frames` positive frames spanning
  `confirm_seconds` or longer. Defaults are 8 frames and 3 seconds.
- Brief gaps up to `max_detection_gap_seconds` are tolerated. A longer gap
  or a lost stream resets confirmation. Notifications require a fresh detection.
- Repeated notifications are limited by `cooldown_seconds`.
- On macOS, each emitted alert plays the Sosumi sound. Set
  `alert.audible_bell: false` in `config.yaml` to mute it.
- Losing a stream triggers bounded reconnection attempts; disconnection is
  never reported as a safe result.

A longer confirmation delay reduces nuisance alerts but delays warnings.

## 3. Optional YOLO upgrade

For real fire/smoke classification, create or obtain a legally usable, reviewed
YOLO dataset and check its class IDs. This template maps `0` to `fire` and `1`
to `smoke`.

```bash
python -m pip install -r requirements-yolo.txt
python train.py --data dataset/data.yaml --epochs 100 --install-best
python yolo_main.py
```

The default `yolo11n.pt` starting checkpoint may be downloaded by Ultralytics.
Training output goes to `runs/fireguard/fire-smoke/`. Only a genuine trained
output is copied to `models/best.pt`. For offline training, pass a local base
checkpoint with `--base-model /path/to/checkpoint.pt`.

Before any deployment, use a held-out test set and measure recall, precision,
false alarms per hour, and behavior on each actual camera.

## Tests and local checks

```bash
python -m unittest discover -s tests -v
python -m compileall -q main.py yolo_main.py train.py src tests
```

A live camera check additionally requires camera permission. The optional YOLO
check requires genuine `models/best.pt`; the OpenCV demo does not.
