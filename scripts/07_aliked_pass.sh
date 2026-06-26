#!/usr/bin/env bash
# 07_aliked_pass.sh — "extract more data" pass: 2x the frames + ALIKED learned
# features + LightGlue matching. ALIKED fires on low-texture / repetitive surfaces
# that SIFT misses (smooth walls, pavement), so this registers more and fills weak
# areas. Writes to a SEPARATE workspace so the original stays intact for comparison.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

IMG_HI="$WORKDIR/images_hi"
CDIR="$WORKDIR/colmap_hi"
DB="$CDIR/database.db"; SP="$CDIR/sparse"; DN="$CDIR/dense"
FPS_HI="${FPS_HI:-6}"                       # 2x the original 3 fps → more views
ALIKED_FEATS="${ALIKED_FEATS:-4096}"        # ALIKED default is 2048; raise for density
DMAX="${DENSE_MAX_IMAGE_SIZE:-1600}"
mkdir -p "$CDIR" "$SP"

echo "==> [1/6] extract frames @ ${FPS_HI} fps"
if [[ $(ls "$IMG_HI" 2>/dev/null | wc -l) -lt 5 ]]; then
  rm -rf "$IMG_HI"; mkdir -p "$IMG_HI"
  ffmpeg -hide_banner -loglevel warning -stats -i "$VIDEO_FILE" \
    -vf "fps=${FPS_HI},scale=${FRAME_WIDTH}:-2:flags=lanczos" -q:v "${JPEG_QUALITY}" \
    "$IMG_HI/frame_%06d.jpg"
fi
echo "    frames: $(ls "$IMG_HI" | wc -l)"

echo "==> [2/6] ALIKED feature extraction (auto-downloads ONNX models first run)"
colmap feature_extractor \
  --database_path "$DB" --image_path "$IMG_HI" \
  --ImageReader.single_camera 1 --ImageReader.camera_model "$CAMERA_MODEL" \
  --FeatureExtraction.type ALIKED_N16ROT --FeatureExtraction.use_gpu 1 \
  --FeatureExtraction.max_image_size "${ALIKED_MAX_IMG:-1024}" \
  --AlikedExtraction.max_num_features "$ALIKED_FEATS"

echo "==> [3/6] ALIKED + LightGlue sequential matching"
colmap sequential_matcher \
  --database_path "$DB" --SequentialMatching.overlap "$MATCH_OVERLAP" \
  --FeatureMatching.type ALIKED_LIGHTGLUE --FeatureMatching.use_gpu 1

echo "==> [4/6] incremental mapper"
rm -rf "$SP"; mkdir -p "$SP"
colmap mapper --database_path "$DB" --image_path "$IMG_HI" --output_path "$SP"

# pick model with most registered images
BEST=""; BN=-1
for d in "$SP"/*/; do
  [[ -f "${d}images.bin" ]] || continue
  n=$(colmap model_analyzer --path "${d%/}" 2>&1 | sed -n 's/.*Registered images: \([0-9]\+\).*/\1/p' | head -1); n=${n:-0}
  (( n > BN )) && { BN=$n; BEST="${d%/}"; }
done
[[ -n "$BEST" ]] || { echo "ERROR: mapper produced no model"; exit 1; }
colmap model_converter --input_path "$BEST" --output_path "$BEST" --output_type TXT
echo "    best model: $BEST"
colmap model_analyzer --path "$BEST" 2>&1 | grep -iE 'Registered images|Points'

echo "==> [5/6] dense MVS (max ${DMAX}px)"
rm -rf "$DN"; mkdir -p "$DN"
colmap image_undistorter --image_path "$IMG_HI" --input_path "$BEST" \
  --output_path "$DN" --output_type COLMAP --max_image_size "$DMAX"
colmap patch_match_stereo --workspace_path "$DN" \
  --PatchMatchStereo.geom_consistency true \
  --PatchMatchStereo.max_image_size "$DMAX" \
  --PatchMatchStereo.cache_size "$DENSE_CACHE_SIZE"
colmap stereo_fusion --workspace_path "$DN" --workspace_format COLMAP \
  --input_type geometric --output_path "$DN/fused.ply"

echo "==> [6/6] DONE"
echo "    ORIGINAL dense points : 1,161,597"
printf "    ALIKED   dense points : "; grep -a -m1 'element vertex' "$DN/fused.ply" | awk '{print $3}'
