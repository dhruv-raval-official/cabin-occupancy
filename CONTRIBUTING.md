# Contributing to cabin-occupancy

Thank you for considering contributing to **cabin-occupancy**!

## Development Setup

```bash
git clone https://github.com/dhruv-raval-official/cabin-occupancy.git
cd cabin-occupancy
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running Tests & Linting

Unit tests mock the detector and camera feeds, so no webcam, GPU, or model weights are required:

```bash
pytest
ruff check .
```

## Design Guidelines

- **Privacy first**: Never persist video frames or images to disk, logs, or API responses.
- **Type hints**: Keep full type annotations across `app/` and `tests/`.
- **Clean boundaries**: Keep detector backends (`PersonDetector`) and notification hooks (`StatusChangeHook`) decoupled from camera worker and API code.
- **Credentials**: Never commit `config.yaml` or real camera RTSP URLs/passwords. Use `config.example.yaml` for template changes.
