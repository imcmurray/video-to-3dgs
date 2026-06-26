#!/usr/bin/env bash
# 02_extract_frames.sh — extract evenly-spaced frames with ffmpeg, downscaled.
# Output: images/frame_000001.jpg … (zero-padded so COLMAP orders them by time).
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

[[ -f "$VIDEO_FILE" ]] || { echo "ERROR: $VIDEO_FILE not found. Run 01_download.sh first."; exit 1; }

rm -rf "$IMAGES_DIR"; mkdir -p "$IMAGES_DIR"
echo "==> Extracting frames @ ${FPS} fps, width<=${FRAME_WIDTH}px, q=${JPEG_QUALITY}"

# -vf fps=N  : sample N frames per second (drops near-duplicates automatically)
# scale      : downscale to FRAME_WIDTH wide, height auto (-2 keeps it even & AR-correct)
# -q:v       : JPEG quality. Zero-padded %06d so lexical order == temporal order.
ffmpeg -hide_banner -loglevel warning -stats \
  -i "$VIDEO_FILE" \
  -vf "fps=${FPS},scale=${FRAME_WIDTH}:-2:flags=lanczos" \
  -q:v "${JPEG_QUALITY}" \
  "$IMAGES_DIR/frame_%06d.jpg"

COUNT=$(find "$IMAGES_DIR" -name 'frame_*.jpg' | wc -l)
echo "==> Extracted $COUNT frames to $IMAGES_DIR"
[[ "$COUNT" -ge 20 ]] || echo "WARNING: <20 frames. Increase CLIP_DURATION or FPS for a usable reconstruction."
