#!/usr/bin/env bash
# 06_render_textured.sh — produce the final colored flythrough from the OpenMVS mesh.
#
# We do NOT use OpenMVS's photo-atlas texture: on sparse handheld footage its UVs
# land in the atlas's black inter-chip gaps and render black (verified extensively).
# Instead we take OpenMVS's clean FULL-RES mesh (scene_mesh.ply — tighter & less
# ballooned than COLMAP Poisson) and colour each vertex from the nearest dense-cloud
# point. Vertex colours render reliably (shadeless emission) — no atlas/UV fragility.
# Run scripts/05_openmvs_texture.sh first (it produces scene_mesh.ply).
set -euo pipefail
cd "$(dirname "$0")/.."
source ./config.sh
MVS="$WORKDIR/openmvs"
R="$WORKDIR/render"
mkdir -p "$R"

MESH="${MESH:-$MVS/scene_mesh.ply}"     # full-res OpenMVS mesh (no decimation)
echo "==> waiting for OpenMVS mesh ($MESH)…"
until [[ -f "$MESH" ]]; do sleep 5; done

echo "==> colour the full OpenMVS mesh from the dense point cloud + render Tier-2 still"
blender --background "$BLEND_FILE" --python scripts/blender_color_mesh.py -- \
  --mesh TexturedMesh --import-ply "$MESH" --cloud DenseCloud \
  --frame 45 --res 1280x720 --samples 48 \
  --still "$R/cmp_tier2.png" --out "$BLEND_FILE"

# Stitch the comparison if a Tier-1 (Poisson) still exists from an earlier pass.
if [[ -f "$R/cmp_tier1.png" ]]; then
  ffmpeg -y -hide_banner -loglevel error -i "$R/cmp_tier1.png" -i "$R/cmp_tier2.png" \
    -filter_complex hstack "$R/comparison.png" && echo "==> comparison.png updated"
fi

echo "==> full colored steadicam flythrough @1080p"
blender --background "$BLEND_FILE" --python scripts/blender_render_flythrough.py -- \
  --out "$R/flythrough_openmvs_1080p.mp4" --res 1920x1080 --samples 64

echo "==> DONE"
ls -lh "$R/flythrough_openmvs_1080p.mp4"
