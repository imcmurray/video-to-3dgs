#!/usr/bin/env bash
# 01_download.sh — download the YouTube clip with yt-dlp and trim to the segment
# we care about. Trimming at download time keeps the file small and the pipeline fast.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

echo "==> Downloading: $VIDEO_URL"
echo "    segment: start=${CLIP_START}s duration=${CLIP_DURATION:-(to end)}s"

# Build the --download-sections argument (yt-dlp can trim during download,
# avoiding a multi-GB full download). Format *HH:MM:SS-HH:MM:SS or *start-inf.
if [[ -n "${CLIP_DURATION}" ]]; then
  SECTION="*${CLIP_START}-$(( CLIP_START + CLIP_DURATION ))"
else
  SECTION="*${CLIP_START}-inf"
fi

# -S picks the best <=1080p mp4 (we downscale further at frame extraction anyway;
# pulling 4K just wastes bandwidth and disk). --force-keyframes makes the cut clean.
yt-dlp \
  --download-sections "$SECTION" \
  --force-keyframes-at-cuts \
  -S "res:1080,ext:mp4:m4a" \
  --recode-video mp4 \
  -o "$VIDEO_FILE" \
  "$VIDEO_URL"

echo "==> Saved: $VIDEO_FILE"
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,avg_frame_rate,nb_frames \
  -of default=noprint_wrappers=1 "$VIDEO_FILE" || true
