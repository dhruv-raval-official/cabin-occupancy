# cabin-occupancy

Privacy-first local meeting cabin occupancy detector using **OpenCV**, **Ultralytics YOLOv8n**, and **FastAPI**, with a **Docker + MediaMTX** simulator for local RTSP testing before connecting real office CCTV cameras.

---

## Privacy Guarantee

- **No video or frames are ever saved to disk.**
- **No video or frames are ever exposed via HTTP/API.**
- Each worker grabs a single frame into memory, runs person detection (COCO class `0`), updates the in-memory status, and immediately discards the frame reference.
- Even `--debug-view` only renders ephemeral local OpenCV windows in memory for testing.

---

## Architecture & Project Structure

```text
cabin-occupancy/
├── app/
│   ├── api.py             # FastAPI endpoints (/api/cabins, /health) & mobile-friendly dashboard (/)
│   ├── config.py          # Pydantic config schema & YAML loader
│   ├── detector.py        # PersonDetector protocol & shared YOLOv8nDetector (class 0 only)
│   ├── logging_config.py  # Structured JSON logging
│   ├── main.py            # CLI entrypoint (--config, --debug-view) & lifecycle
│   ├── state.py           # Thread-safe in-memory StateStore, debounce logic, & status hooks
│   └── worker.py          # Independent per-cabin CameraWorker threads + fresh-frame grabbing
├── docker/
│   └── mediamtx.yml       # MediaMTX RTSP server config
├── scripts/
│   ├── push_rtsp.sh       # Loops sample_videos/*.mp4 into MediaMTX via FFmpeg
│   └── run.ps1            # Windows PowerShell helper script
├── sample_videos/         # Gitignored folder for local .mp4 test clips
├── tests/                 # Unit tests (mocked detector & capture; no GPU/camera required)
├── config.example.yaml    # 3-cabin template (webcam + 2 MediaMTX RTSP streams)
├── config.webcam.example.yaml  # Minimal 1-cabin webcam-only template
├── docker-compose.yml     # MediaMTX + FFmpeg local RTSP camera simulator
└── Makefile               # make rtsp / make run / make test / make lint
```

### Key Design Decisions

1. **Isolated per-cabin threads (`CameraWorker`)**: One unreachable or lagging camera sets only that cabin to `unknown` with exponential backoff retry; all other cabins keep polling normally.
2. **Latest-frame grabbing**: RTSP and webcam streams buffer frames internally. Workers configure minimal buffer size and drain stale buffered frames before inference, reopening the stream if reads fail.
3. **Anti-flicker debounce (`StateStore`)**:
   - Transitions to `occupied` **immediately** when at least 1 person is detected.
   - Transitions to `free` only after `free_after_empty_checks` consecutive empty checks (default `2`).
4. **Shared single-model detector (`YOLOv8nDetector`)**: Loads YOLOv8n once and protects inference with a lock so CPU-only laptops (e.g., 8 GB RAM) don't load multiple copies of PyTorch/YOLO into memory.
5. **Extensible boundaries for future integrations**:
   - `PersonDetector` protocol lets you swap YOLOv8n for ONNX Runtime or native Hikvision/CP Plus human-detection events later.
   - `StateStore.register_hook(...)` emits `StatusChangeEvent` callbacks for future Slack/Teams webhooks or cloud dashboard syncing.

---

## Quick Start (Laptop Webcam Only — Minimal Test)

Requires **Python 3.11+**. No Docker needed for webcam-only testing.

```bash
git clone https://github.com/dhruv-raval-official/cabin-occupancy.git
cd cabin-occupancy

python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Run with your laptop webcam (`source: 0`) and open local bounding-box preview windows:

```bash
python -m app.main --config config.webcam.example.yaml --debug-view
```

Open the dashboard in your browser: **http://127.0.0.1:8000**

> Press `q` in the preview window (or `Ctrl+C` in the terminal) to shut down cleanly.

---

## Full Local Setup (Webcam + Simulated RTSP Cameras)

### 1. Add sample videos

Download 2 short `.mp4` stock clips into `./sample_videos/` (gitignored):
- `sample_videos/cabin1.mp4` — people sitting or walking in a meeting room (occupied test)
- `sample_videos/cabin2.mp4` — an empty meeting room (free test)

Where to find free CC0/royalty-free clips:
- Search **"meeting room office people"** and **"empty conference room"** on **Pexels Videos** (`pexels.com/videos`) or **Pixabay Videos** (`pixabay.com/videos`), and download small MP4s (e.g., 720p).

> **Tip (No Docker?):** You can also point `source` in `config.yaml` directly to `"./sample_videos/cabin1.mp4"` — `CameraWorker` automatically loops local `.mp4` files for testing without Docker.

### 2. Start MediaMTX RTSP simulator

```bash
make rtsp
# or: docker compose up -d
```

Every `sample_videos/<name>.mp4` file is automatically looped as `rtsp://localhost:8554/<name>` (so `cabin1.mp4` becomes `rtsp://localhost:8554/cabin1`).

### 3. Create `config.yaml` and run

```bash
cp config.example.yaml config.yaml
# Windows PowerShell: Copy-Item config.example.yaml config.yaml

make run
# or with live bounding boxes:
make debug
```

---

## Configuration (`config.yaml`)

```yaml
poll_interval_seconds: 15      # How often each cabin is polled
free_after_empty_checks: 2     # Consecutive empty polls before marking "free"
confidence_threshold: 0.5      # YOLOv8n person detection threshold (0.0 - 1.0)
model_path: "yolov8n.pt"       # Auto-downloaded by Ultralytics on first run

cabins:
  - id: "cabin-webcam"
    name: "Laptop Webcam (Test)"
    source: 0                  # Integer webcam index

  - id: "cabin-alpha"
    name: "Cabin Alpha"
    source: "rtsp://localhost:8554/cabin1"  # RTSP URL (or local .mp4 path)
```

---

## API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Mobile-friendly single-page HTML dashboard (auto-refreshes every 5s) |
| `GET` | `/api/cabins` | List all cabins with `status`, `people_count`, `last_checked`, `last_changed`, `error` |
| `GET` | `/api/cabins/{id}` | Single cabin status (`404` if not found) |
| `GET` | `/health` | Service health & status summary counts |

---

## Running Tests & Linting

```bash
pytest
ruff check .
```

---

## License

Released under the [MIT License](LICENSE).
