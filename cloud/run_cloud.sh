#!/usr/bin/env bash
# run_cloud.sh — on the cloud box (after setup_cloud.sh + unpacking the uploaded tarball):
#   Track A = a proper, full-quality CUDA Gaussian splat (reliable, clearly better).
#   Track B = generative novel-view completion (experimental; invents unseen detail).
set -euo pipefail
eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"; conda activate v3dgs

DATA="${DATA:-$HOME/colmap_hi/dense}"     # uploaded: images/ + sparse/

# ============================================================================
# TRACK A — full-quality CUDA splat with nerfstudio (gsplat / splatfacto-big)
# On a 24 GB GPU you can train at full image resolution with no splat cap.
# ============================================================================
echo "==> [A] importing COLMAP into nerfstudio format"
ns-process-data images --data "$DATA/images" --output-dir "$HOME/ns_data" \
  --skip-colmap --colmap-model-path "$DATA/sparse" || true

echo "==> [A] training splatfacto-big (full quality)"
ns-train splatfacto-big --data "$HOME/ns_data" \
  --pipeline.model.cull-alpha-thresh 0.005 \
  --max-num-iterations 30000 --viewer.quit-on-train-completion True

echo "==> [A] export the trained splat to .ply"
ns-export gaussian-splat --load-config "$(ls -t outputs/*/splatfacto-big/*/config.yml | head -1)" \
  --output-dir "$HOME/out_splat"
echo "    -> $HOME/out_splat/*.ply  (download this; open in SuperSplat)"

# ============================================================================
# TRACK B — generative completion (OPTIONAL, experimental)
# Render novel viewpoints (looking off-path / backward), let a diffusion model
# hallucinate plausible-but-photoreal content, then re-distill. ViewCrafter does
# the novel-view diffusion from the COLMAP point cloud; see its README for the
# exact CLI (it changes between releases).
# ============================================================================
if [[ "${RUN_GENERATIVE:-0}" == "1" ]]; then
  echo "==> [B] generative novel-view completion (ViewCrafter)"
  cd "$HOME/ViewCrafter"
  echo "    Use the trained splat + COLMAP cloud as the conditioning geometry, define a"
  echo "    camera trajectory that looks where the video DIDN'T, and run ViewCrafter's"
  echo "    sparse-view / point-cloud render-and-diffuse pipeline (see README_*.md)."
  echo "    Then re-train the splat including the generated views (the render->fix->distill loop)."
fi

echo "==> done. Download out_splat/*.ply back to your machine."
