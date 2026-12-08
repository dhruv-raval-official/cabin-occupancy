param(
    [Parameter(Position = 0)]
    [ValidateSet("run", "webcam", "debug", "test", "lint", "rtsp", "rtsp-down")]
    [string]$Task = "webcam",
    [string]$Config = "config.yaml"
)

$ErrorActionPreference = "Stop"

switch ($Task) {
    "webcam" {
        python -m app.main --config config.webcam.example.yaml --debug-view
    }
    "run" {
        python -m app.main --config $Config
    }
    "debug" {
        python -m app.main --config $Config --debug-view
    }
    "test" {
        python -m pytest
    }
    "lint" {
        python -m ruff check .
    }
    "rtsp" {
        docker compose up -d
    }
    "rtsp-down" {
        docker compose down
    }
}
