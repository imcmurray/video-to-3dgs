#!/usr/bin/env bash
# setup.sh — install all dependencies on EndeavourOS / Arch (RTX 3050).
# Idempotent: re-running skips anything already present.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

# Optional tracks. Brush (3D Gaussian Splatting) is opt-in because building it
# compiles a large third-party Rust project: ./setup.sh --with-brush
WITH_BRUSH=0
for a in "$@"; do [[ "$a" == "--with-brush" ]] && WITH_BRUSH=1; done

echo "==> Refreshing package DB + full system upgrade (pacman -Syu)…"
# Arch requires this before installing new packages. Skipping it causes the
# "partial upgrade" 404 where pacman asks mirrors for a now-deleted package version.
sudo pacman -Syu --noconfirm

echo "==> Installing system packages (pacman)…"
# blender, ffmpeg, yt-dlp are in the official repos. wget for the vocab tree.
sudo pacman -S --needed --noconfirm blender ffmpeg yt-dlp wget

echo "==> Installing COLMAP with CUDA (AUR via yay)…"
# 'colmap' in the AUR builds with CUDA if a CUDA toolkit is present. We pull
# cuda too so GPU feature extraction + dense MVS work on the 3050.
# COLMAP 4.x also hard-depends on onnxruntime-cuda (deep features). It's a repo
# package, but it CONFLICTS with the default onnxruntime-cpu — installing it here
# (with --noconfirm to accept the replacement) avoids yay's build aborting with
# "Missing dependencies: onnxruntime-cuda".
if ! command -v colmap >/dev/null 2>&1; then
  # --noconfirm defaults the "Remove conflicting pkg?" prompt to NO, so it won't
  # swap onnxruntime-cpu for the -cuda variant on its own. Remove it explicitly
  # first (-Rdd skips the dep check; the -cuda variant re-provides onnxruntime).
  if pacman -Qq onnxruntime-cpu >/dev/null 2>&1; then
    sudo pacman -Rdd --noconfirm onnxruntime-cpu
  fi
  sudo pacman -S --needed --noconfirm cuda onnxruntime-cuda
  # Build COLMAP from the AUR with makepkg directly, NOT yay. The AUR colmap's
  # stale .SRCINFO advertises the onnxruntime-cpu provider, so yay --noconfirm
  # tries to install it and conflicts with the -cuda variant. makepkg evaluates
  # the real PKGBUILD (_BUILD_CUDA=ON → wants onnxruntime-cuda, already present).
  COLMAP_BUILD="$(mktemp -d)"
  git clone --depth 1 https://aur.archlinux.org/colmap.git "$COLMAP_BUILD/colmap"
  ( cd "$COLMAP_BUILD/colmap" && BUILD_CUDA=ON makepkg -si --noconfirm )
  rm -rf "$COLMAP_BUILD"
else
  echo "    colmap already installed: $(command -v colmap)"
fi

# NOTE: vocab-tree / loop-detection download intentionally removed.
# COLMAP 4.x (May-2025+) loads only FAISS-format vocab trees, but every public
# pre-built tree (demuc.de and the AUR-bundled /usr/share/colmap/*.bin) is still
# the legacy FLANN format and makes sequential_matcher abort. Loop detection is
# therefore OFF by default (LOOP_DETECTION=0 in config.sh); sequential matching
# alone is sufficient for short clips. To use it, build a faiss tree yourself:
#   colmap vocab_tree_builder --database_path <db> --vocab_tree_path "$VOCAB_TREE"

echo "==> Installing OpenMVS (AUR) for the mesh track (scripts 05/07)…"
if ! command -v ReconstructMesh >/dev/null 2>&1; then
  yay -S --needed --noconfirm openmvs
else
  echo "    OpenMVS already installed."
fi

# ----------------------------------------------------------------------------
# Optional: Brush (3D Gaussian Splatting). Rust/wgpu/Vulkan — NO CUDA/PyTorch.
# Builds a third-party repo (executes its build scripts); opt in with --with-brush.
# ----------------------------------------------------------------------------
if [[ "$WITH_BRUSH" == "1" ]]; then
  echo "==> Installing Brush prerequisites (rust + vulkan)…"
  sudo pacman -S --needed --noconfirm rustup vulkan-icd-loader vulkan-tools
  command -v cargo >/dev/null 2>&1 || rustup default stable
  if [[ ! -x "$WORKDIR/tools/brush/target/release/brush-cli" ]]; then
    echo "==> Cloning + building Brush (large compile, ~15-30 min)…"
    mkdir -p "$WORKDIR/tools"
    [[ -d "$WORKDIR/tools/brush" ]] || \
      git clone --depth 1 https://github.com/ArthurBrussee/brush.git "$WORKDIR/tools/brush"
    ( cd "$WORKDIR/tools/brush" && cargo build --release -p brush-cli )
  else
    echo "    Brush already built."
  fi
fi

echo "==> Verifying toolchain…"
for t in yt-dlp ffmpeg colmap blender; do
  printf "    %-10s " "$t"; command -v "$t" || { echo "MISSING"; exit 1; }
done
for t in ReconstructMesh TextureMesh; do
  printf "    %-10s " "$t"; command -v "$t" || echo "missing (mesh track — install openmvs)"
done
[[ "$WITH_BRUSH" == "1" ]] && { printf "    %-10s " "brush-cli"; ls "$WORKDIR/tools/brush/target/release/brush-cli" 2>/dev/null || echo "not built"; }
echo "==> GPU:"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "==> Setup complete."
