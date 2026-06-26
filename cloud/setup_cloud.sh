#!/usr/bin/env bash
# setup_cloud.sh — provision a rented GPU box (Ubuntu 22.04 + NVIDIA driver + CUDA 12.x,
# e.g. a RunPod / Vast.ai "PyTorch 2.x CUDA 12.1" template) with the proper PyTorch-CUDA
# 3DGS + generative stack that a 6 GB / Python-3.14 local machine cannot run.
#
# Target: a 24 GB GPU (RTX 4090 / A10 / A100). Run on the cloud box, not locally.
set -euo pipefail

echo "==> system deps"
sudo apt-get update -y
sudo apt-get install -y git wget ffmpeg colmap build-essential

# --- miniconda + a Python 3.10 env (the version the 3DGS ecosystem supports) ---
if ! command -v conda >/dev/null 2>&1; then
  wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/mc.sh
  bash /tmp/mc.sh -b -p "$HOME/miniconda3"
  eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
fi
eval "$("$HOME/miniconda3/bin/conda" shell.bash hook)"
conda create -y -n v3dgs python=3.10
conda activate v3dgs

# --- PyTorch with CUDA 12.1 (matches most cloud templates) ---
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# === Track A: a PROPER full-quality CUDA Gaussian splat (reliably better than the
#     6 GB Brush splat). nerfstudio is the most turnkey; it reads COLMAP directly. ===
pip install nerfstudio
# (gsplat builds its CUDA kernels on first run; set the arch if needed, e.g. 4090 = 8.9)
export TORCH_CUDA_ARCH_LIST="8.9"

# === Track B: GENERATIVE novel-view completion (invents photoreal unseen detail) ===
# ViewCrafter — open-source, point-cloud-conditioned video-diffusion novel views.
# (Heavy: downloads multi-GB diffusion checkpoints on first run.)
cd "$HOME"
[ -d ViewCrafter ] || git clone https://github.com/Drexubery/ViewCrafter.git
cd ViewCrafter && pip install -r requirements.txt || \
  echo "  [note] ViewCrafter deps may need manual tweaks — see its README; this is the experimental track"

echo "==> setup complete. conda activate v3dgs ; then run cloud/run_cloud.sh"
