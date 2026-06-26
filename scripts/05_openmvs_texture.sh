#!/usr/bin/env bash
# 05_openmvs_texture.sh — Tier-2 "real" photogrammetry texture via OpenMVS.
# Turns the COLMAP dense reconstruction into a UV-unwrapped mesh + photo-projected
# texture atlas (OBJ/MTL/PNG). Reuses COLMAP's fused.ply, so NO DensifyPointCloud
# (the GPU-heavy step) is needed — friendly to the 6 GB RTX 3050.
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh

MVS="$WORKDIR/openmvs"
mkdir -p "$MVS"

# Tunables
TEX_RES_LEVEL="${TEX_RES_LEVEL:-0}"      # 0 = full-res images (sharpest). 1/2 = downscale if RAM-tight.
MAX_TEX_SIZE="${MAX_TEX_SIZE:-8192}"     # atlas size cap; splits into more pages if exceeded.
EMPTY_COLOR="${EMPTY_COLOR:-10066329}"   # 0x999999 neutral grey for faces no photo covers.

# === 1. COLMAP dense workspace → scene.mvs (idempotent) ======================
if [[ ! -f "$MVS/scene.mvs" ]]; then
  echo "==> [1/3] InterfaceCOLMAP"
  InterfaceCOLMAP -w "$DENSE_DIR" -i "$DENSE_DIR" \
    --image-folder "$DENSE_DIR/images" -o "$MVS/scene.mvs"
else
  echo "==> [1/3] scene.mvs exists — skipping InterfaceCOLMAP"
fi

# === 2. Reconstruct a tight mesh from the dense cloud ========================
# scene.mvs already carries COLMAP's fused dense points + per-point visibility,
# so ReconstructMesh meshes directly (graph-cut, CPU). Far less ballooning than
# COLMAP's Poisson mesher → fewer smeared edges.
# ReconstructMesh's --export-type defaults to ply, so the mesh lands as a .ply
# (the -o extension is ignored); we feed that mesh to TextureMesh via -m below.
if [[ ! -f "$MVS/scene_mesh.ply" ]]; then
  echo "==> [2/3] ReconstructMesh"
  ReconstructMesh -w "$MVS" -i "$MVS/scene.mvs" -o "$MVS/scene_mesh.ply" --smooth 2
else
  echo "==> [2/3] scene_mesh.ply exists — skipping ReconstructMesh"
fi

# === 3. Project source photos into a texture atlas → OBJ =====================
# -i = scene (cameras/images), -m = the reconstructed mesh to texture.
# --close-holes (default 30) fills small gaps in the surface automatically.
echo "==> [3/3] TextureMesh (resolution-level=$TEX_RES_LEVEL, max=$MAX_TEX_SIZE)"
TextureMesh -w "$MVS" -i "$MVS/scene.mvs" -m "$MVS/scene_mesh.ply" -o "$MVS/model.obj" \
  --export-type obj \
  --resolution-level "$TEX_RES_LEVEL" \
  --max-texture-size "$MAX_TEX_SIZE" \
  --empty-color "$EMPTY_COLOR"

echo "==> Textured model written:"
ls -lh "$MVS"/model.* 2>/dev/null
