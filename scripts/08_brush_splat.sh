#!/usr/bin/env bash
# 08_brush_splat.sh — train a 3D Gaussian Splat with Brush (Rust/wgpu, no CUDA)
# on the ALIKED COLMAP data, export the .ply, and render the held-out (eval) walk
# viewpoints to PNG so they can be assembled into a splat flythrough for comparison.
# VRAM-safe defaults for the 6 GB RTX 3050.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

BRUSH="$WORKDIR/tools/brush/target/release/brush-cli"
DATA="${DATA:-$WORKDIR/colmap_hi/dense}"     # undistorted images + sparse model
OUT="$WORKDIR/splat"
mkdir -p "$OUT"

ITERS="${ITERS:-12000}"
MAXRES="${MAXRES:-1024}"      # downscale images (VRAM)
MAXSPLATS="${MAXSPLATS:-1200000}"
SHDEG="${SHDEG:-2}"

echo "==> training Brush splat: $ITERS iters, res<=$MAXRES, <=$MAXSPLATS splats, SH$SHDEG"
"$BRUSH" "$DATA" \
  --total-train-iters "$ITERS" \
  --max-resolution "$MAXRES" \
  --max-splats "$MAXSPLATS" \
  --sh-degree "$SHDEG" \
  --eval-split-every "${EVAL_SPLIT:-2}" \
  --eval-every 100000 \
  --eval-save-to-disk \
  --export-every "$ITERS" \
  --export-path "$OUT" \
  --export-name "splat_{iter}.ply"

echo "==> DONE"
ls -lh "$OUT"/*.ply 2>/dev/null
echo "eval PNGs (splat rendered at held-out walk viewpoints):"
find "$OUT" -name '*.png' | wc -l
