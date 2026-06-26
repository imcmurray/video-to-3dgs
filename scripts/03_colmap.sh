#!/usr/bin/env bash
# 03_colmap.sh — full COLMAP SfM (+ optional dense MVS & mesh), tuned for video
# from a single handheld camera on a 6 GB RTX 3050.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

[[ -d "$IMAGES_DIR" ]] || { echo "ERROR: no images/. Run 02_extract_frames.sh first."; exit 1; }

# --- GPU detection: use CUDA if a GPU is visible, else fall back to CPU --------
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
  USE_GPU=1; echo "==> GPU detected → CUDA enabled for feature extraction & dense MVS."
else
  USE_GPU=0; echo "==> No GPU → CPU mode (dense MVS will be skipped)."
fi

mkdir -p "$(dirname "$DB_PATH")" "$SPARSE_DIR"

# === 1. Feature extraction ===================================================
# single_camera 1: every frame is from the SAME physical camera, so COLMAP shares
# one intrinsics block — far more stable than solving focal length per frame.
echo "==> [1/5] Feature extraction"
colmap feature_extractor \
  --database_path "$DB_PATH" \
  --image_path "$IMAGES_DIR" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model "$CAMERA_MODEL" \
  --FeatureExtraction.use_gpu "$USE_GPU" \
  --SiftExtraction.estimate_affine_shape 1 \
  --SiftExtraction.domain_size_pooling 1   # both flags help with motion blur

# === 2. Sequential matching (the right matcher for VIDEO) ====================
# Frames are temporally ordered, so we only match each frame to its neighbours
# (overlap) instead of all-pairs. loop_detection + vocab tree re-links the path
# when the walker revisits a spot, killing long-range drift.
echo "==> [2/5] Sequential matching (overlap=$MATCH_OVERLAP, loop=$LOOP_DETECTION)"
LOOP_ARGS=()
if [[ "$LOOP_DETECTION" == "1" && -f "$VOCAB_TREE" ]]; then
  LOOP_ARGS=(--SequentialMatching.loop_detection 1
             --SequentialMatching.vocab_tree_path "$VOCAB_TREE")
fi
colmap sequential_matcher \
  --database_path "$DB_PATH" \
  --SequentialMatching.overlap "$MATCH_OVERLAP" \
  --FeatureMatching.use_gpu "$USE_GPU" \
  "${LOOP_ARGS[@]}"

# === 3. Sparse reconstruction (incremental mapper) ===========================
echo "==> [3/5] Sparse reconstruction (incremental mapper)"
rm -rf "$SPARSE_DIR"; mkdir -p "$SPARSE_DIR"   # start clean so old fragments don't linger
colmap mapper \
  --database_path "$DB_PATH" \
  --image_path "$IMAGES_DIR" \
  --output_path "$SPARSE_DIR"

# mapper writes one or more models in sparse/0, sparse/1, … Pick the one with the
# MOST registered images (not lexically-first — that can be a junk fragment).
BEST=$(pick_best_model)
[[ -n "$BEST" ]] || { echo "ERROR: reconstruction failed (no model). Try more frames / lower FPS / SIMPLE_RADIAL."; exit 1; }
echo "    best model: $BEST ($(colmap model_analyzer --path "$BEST" 2>&1 | sed -n 's/.*Registered images: //p' | head -1) images)"

# Also export a human-readable TXT model (cameras.txt/images.txt/points3D.txt)
# right next to the .bin — the Blender importer reads these.
colmap model_converter --input_path "$BEST" --output_path "$BEST" --output_type TXT
colmap model_converter --input_path "$BEST" --output_path "$SPARSE_DIR/sparse_points.ply" --output_type PLY
echo "    sparse cloud → $SPARSE_DIR/sparse_points.ply"

# === 4. Dense MVS (optional, GPU-only) =======================================
if [[ "$RUN_DENSE" == "1" && "$USE_GPU" == "1" ]]; then
  echo "==> [4/5] Dense MVS (this is the slow part)"
  rm -rf "$DENSE_DIR"; mkdir -p "$DENSE_DIR"
  colmap image_undistorter \
    --image_path "$IMAGES_DIR" --input_path "$BEST" \
    --output_path "$DENSE_DIR" --output_type COLMAP \
    --max_image_size "$DENSE_MAX_IMAGE_SIZE"

  # geom_consistency + capped image size + cache keep us inside 6 GB VRAM.
  colmap patch_match_stereo \
    --workspace_path "$DENSE_DIR" \
    --PatchMatchStereo.geom_consistency true \
    --PatchMatchStereo.max_image_size "$DENSE_MAX_IMAGE_SIZE" \
    --PatchMatchStereo.cache_size "$DENSE_CACHE_SIZE"

  colmap stereo_fusion \
    --workspace_path "$DENSE_DIR" \
    --workspace_format COLMAP --input_type geometric \
    --output_path "$DENSE_DIR/fused.ply"
  echo "    dense cloud → $DENSE_DIR/fused.ply"

  # === 5. Mesh (optional) ====================================================
  if [[ "$BUILD_MESH" == "1" ]]; then
    echo "==> [5/5] Poisson meshing"
    colmap poisson_mesher \
      --input_path "$DENSE_DIR/fused.ply" \
      --output_path "$DENSE_DIR/meshed-poisson.ply"
    echo "    mesh → $DENSE_DIR/meshed-poisson.ply"
  fi
else
  echo "==> [4/5] Dense MVS skipped (RUN_DENSE=$RUN_DENSE, GPU=$USE_GPU)."
fi

echo "==> COLMAP done. Model: $BEST"
