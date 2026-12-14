# Model weights

No trained fire/smoke weights are included in this project.

After training, copy the real Ultralytics output into this directory:

```bash
cp runs/fireguard/fire-smoke/weights/best.pt models/best.pt
```

The application deliberately exits with a clear error when the configured
weights file is missing. A generic YOLO checkpoint does **not** become a
fire/smoke detector unless its classes include fire and smoke.

