#!/usr/bin/env bash
# run_all.sh — master pipeline: download → frames → COLMAP → Blender import.
# Each stage is skippable so you can re-run from the middle.
#   ./run_all.sh                # everything
#   ./run_all.sh --from colmap  # skip download+frames, start at COLMAP
#   ./run_all.sh --to colmap    # stop after COLMAP (no Blender)
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

FROM="download"; TO="blender"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2;;
    --to)   TO="$2";   shift 2;;
    *) echo "unknown arg: $1"; exit 1;;
  esac
done

stage_num() { case "$1" in download) echo 0;; frames) echo 1;; colmap) echo 2;; blender) echo 3;; esac; }
should_run() { [[ $(stage_num "$1") -ge $(stage_num "$FROM") && $(stage_num "$1") -le $(stage_num "$TO") ]]; }

run() { echo; echo "########## $1 ##########"; if ! "${@:2}"; then echo "FAILED at: $1"; exit 1; fi; }

should_run download && run "1. DOWNLOAD"        bash scripts/01_download.sh
should_run frames   && run "2. EXTRACT FRAMES"  bash scripts/02_extract_frames.sh
should_run colmap   && run "3. COLMAP SfM/MVS"  bash scripts/03_colmap.sh

if should_run blender; then
  BEST=$(pick_best_model)
  [[ -n "$BEST" ]] || { echo "No COLMAP model found — cannot import."; exit 1; }
  DENSE_PLY=""; [[ -f "$DENSE_DIR/fused.ply" ]] && DENSE_PLY="$DENSE_DIR/fused.ply"
  MESH_PLY="";  [[ -f "$DENSE_DIR/meshed-poisson.ply" ]] && MESH_PLY="$DENSE_DIR/meshed-poisson.ply"
  echo; echo "########## 4. BLENDER IMPORT ##########"
  blender --background --python scripts/blender_import.py -- \
    --sparse "$BEST" \
    --dense-ply "$DENSE_PLY" \
    --mesh-ply "$MESH_PLY" \
    --output "$BLEND_FILE"
  echo "==> Open it:  blender $BLEND_FILE"
fi

echo; echo "==> Pipeline complete."
