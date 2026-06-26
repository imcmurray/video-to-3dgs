# config.sh — shared parameters for the LidarVideo photogrammetry pipeline.
# Sourced by every script and by run_all.sh. Edit values here, not in the scripts.
# All paths are relative to the project root unless noted.

# ----------------------------------------------------------------------------
# Input
# ----------------------------------------------------------------------------
# YouTube URL. The &t=220s in the original means "start at 220s"; we honour that
# below with CLIP_START. Strip the &list=... playlist part so yt-dlp grabs ONE video.
VIDEO_URL="https://www.youtube.com/watch?v=NQq8J-YCqWk"

# Trim the clip we actually reconstruct (seconds). Keep segments SHORT for a first
# run — 20–40 s of walking is plenty and keeps COLMAP under an hour on a 3050.
CLIP_START=220        # seconds into the source video (the &t=220s from your URL)
CLIP_DURATION=30      # seconds to keep after CLIP_START. "" = to end of video.

# ----------------------------------------------------------------------------
# Frame extraction
# ----------------------------------------------------------------------------
FPS=3                 # frames/sec to extract. 2–4 is the sweet spot for walking
                      # footage: enough overlap, not thousands of near-dupes.
FRAME_WIDTH=1600      # downscale longest-relevant dim. 1600 is a good speed/detail
                      # tradeoff on 6 GB VRAM. Use 1920 for max detail, 1280 for speed.
JPEG_QUALITY=2        # ffmpeg -q:v (2 = high quality, 31 = worst). 2–4 recommended.

# ----------------------------------------------------------------------------
# COLMAP
# ----------------------------------------------------------------------------
CAMERA_MODEL="OPENCV"     # OPENCV models radial+tangential distortion; good default
                          # for unknown phone/action cams. SIMPLE_RADIAL if it struggles.
MATCH_OVERLAP=10          # sequential matcher: how many neighbouring frames to match.
                          # Higher = more robust to fast motion but slower.
LOOP_DETECTION=0          # 1 = detect revisits (closes drift when the path loops back).
                          # DISABLED: needs a faiss-format vocab tree. The only public
                          # pre-built trees (demuc.de / AUR-bundled) are still the LEGACY
                          # FLANN format, which COLMAP 4.x refuses to load (it switched to
                          # faiss in May-2025). Sequential matching alone is fine for short
                          # clips. Re-enable only with a genuine faiss tree (build one via
                          # `colmap vocab_tree_builder`, or wait for an upstream faiss tree).

RUN_DENSE=1               # 1 = run dense MVS (GPU). 0 = sparse cloud only (fast).
DENSE_MAX_IMAGE_SIZE=1600 # cap for patch_match_stereo. KEEP <=1600 on a 6 GB 3050 or
                          # CUDA will OOM. Drop to 1200 if you still hit out-of-memory.
DENSE_CACHE_SIZE=8        # GB of system RAM for the stereo cache. Lower if you swap.
BUILD_MESH=1              # 1 = also run poisson_mesher to get a textured-ish mesh.

# ----------------------------------------------------------------------------
# Layout (usually no need to touch)
# ----------------------------------------------------------------------------
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VIDEO_FILE="$WORKDIR/input.mp4"
IMAGES_DIR="$WORKDIR/images"
DB_PATH="$WORKDIR/colmap/database.db"
SPARSE_DIR="$WORKDIR/colmap/sparse"
DENSE_DIR="$WORKDIR/colmap/dense"
VOCAB_TREE="$WORKDIR/colmap/vocab_tree.bin"
BLEND_FILE="$WORKDIR/scene.blend"

# ----------------------------------------------------------------------------
# Helper: pick the best COLMAP sub-model.
# The incremental mapper can emit several disconnected fragments (sparse/0,
# sparse/1, …) — e.g. a stray 2-image fragment plus the real 90-image model.
# Naive "sparse/0" selection can grab the junk one, so choose the model with the
# most REGISTERED IMAGES. Echoes the chosen dir path (empty if none).
# ----------------------------------------------------------------------------
pick_best_model() {
  local best="" best_n=-1 d n
  for d in "$SPARSE_DIR"/*/; do
    [[ -f "${d}images.bin" || -f "${d}images.txt" ]] || continue
    n=$(colmap model_analyzer --path "${d%/}" 2>&1 \
        | sed -n 's/.*Registered images: \([0-9]\+\).*/\1/p' | head -1)
    n=${n:-0}
    if (( n > best_n )); then best_n="$n"; best="${d%/}"; fi
  done
  echo "$best"
}
