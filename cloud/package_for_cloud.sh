#!/usr/bin/env bash
# package_for_cloud.sh — bundle everything a cloud GPU needs into one tarball you can
# scp/upload to a rented box. Run this LOCALLY after the pipeline has produced colmap_hi/.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="cloud/upload"
mkdir -p "$OUT"
TAR="cloud/video-to-3dgs-cloud-data.tar"

echo "==> bundling COLMAP (undistorted images + sparse model), frames, splat, scene model…"
# COLMAP undistorted dataset (what 3DGS trainers read), plus the dense cloud for init.
tar -cf "$TAR" \
  colmap_hi/dense/images \
  colmap_hi/dense/sparse \
  colmap_hi/dense/fused.ply \
  $( [ -f splat/splat_40000.ply ] && echo splat/splat_40000.ply || ( [ -f splat/splat_30000.ply ] && echo splat/splat_30000.ply ) ) \
  $( [ -f ai/scene/scene.json ] && echo ai/scene/scene.json ) 2>/dev/null

ls -lh "$TAR"
echo "==> upload it to your cloud box, e.g.:"
echo "    scp $TAR  user@<cloud-ip>:~/"
echo "    # then on the cloud box: tar -xf $(basename "$TAR")"
