#!/bin/sh
set -eu

VIDEO_DIR="/sample_videos"
RTSP_BASE="${RTSP_BASE:-rtsp://mediamtx:8554}"

echo "Waiting for MediaMTX at ${RTSP_BASE}..."
sleep 3

pids=""
found=0

for file in "${VIDEO_DIR}"/*.mp4; do
  [ -e "$file" ] || continue
  found=1
  name=$(basename "$file" .mp4)
  target="${RTSP_BASE}/${name}"
  echo "Streaming ${file} -> ${target} (looping)"
  ffmpeg -hide_banner -loglevel warning \
    -re -stream_loop -1 -i "$file" \
    -c copy -an \
    -f rtsp -rtsp_transport tcp "$target" &
  pids="$pids $!"
done

if [ "$found" -eq 0 ]; then
  echo "ERROR: No .mp4 files found in ./sample_videos/."
  echo "Add sample_videos/cabin1.mp4 and sample_videos/cabin2.mp4, then restart."
  exit 1
fi

trap 'echo "Stopping RTSP streams..."; kill $pids 2>/dev/null || true; exit 0' INT TERM

wait
