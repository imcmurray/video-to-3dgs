# video-to-3dgs

**Turn an ordinary walking video into an explorable 3D scene — a point cloud, a textured mesh, *and* a photorealistic 3D Gaussian Splat — using only free, open-source tools.**

Shot a handheld clip walking through a place (or grabbed one off YouTube)? This pipeline reconstructs that environment in 3D from the RGB pixels alone — no LiDAR, no depth sensor, no paid software. It runs end-to-end on a modest GPU (built and tested on a **6 GB RTX 3050**).

![Fly-through of a 3D Gaussian Splat reconstructed from a walking video](docs/splat-flythrough.gif)

*A photorealistic 3D Gaussian Splat, reconstructed from an ordinary walking video and rendered as a fly-through. [Try the live result in your browser ↓](#what-you-can-do-with-the-splat)*

It produces three increasingly impressive outputs:

| Output | Tool | Best for |
|---|---|---|
| **Point cloud + camera path** | COLMAP | the raw 3D structure + an animated camera that retraces the walk |
| **Colored mesh** | OpenMVS + Blender | a watertight-ish surface you can edit, retopo, relight |
| **3D Gaussian Splat** | [Brush](https://github.com/ArthurBrussee/brush) | a *photorealistic* scene you can fly through (sky, foliage, reflections — no holes) |

### Mesh vs. Gaussian Splat (same camera pose)

![Mesh versus Gaussian splat comparison](docs/mesh-vs-splat.jpg)

*Left: photogrammetry mesh. Right: 3D Gaussian Splat.* The mesh is solid and editable but can't represent sky, thin foliage, or reflections — the splat renders all of it. **For "walk through it" realism, splatting wins decisively.**

---

## What you get

- A fully scripted pipeline: `yt-dlp` → `ffmpeg` → **COLMAP** (SfM/MVS) → **OpenMVS** / **Blender** (mesh) → **Brush** (3D Gaussian Splatting).
- A `.blend` scene with the point cloud, the reconstructed **animated camera**, and the colored mesh — ready for manual refinement.
- Rendered fly-through videos (steadicam-smoothed, true slow-motion capable).
- A standard 3DGS `.ply` you can drop into [SuperSplat](https://superspl.at/), web viewers, or game engines.

## Requirements

**OS:** Built and tested on **Arch / EndeavourOS**. `setup.sh` uses `pacman`/`yay`; on other distros, install the tools below your own way — the pipeline scripts themselves are distro-agnostic (they just need the binaries on `PATH`).

**Tools** (all free/open-source):
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) + [FFmpeg](https://ffmpeg.org/) — download & frame extraction
- [COLMAP](https://colmap.github.io/) **4.x** (with CUDA) — Structure-from-Motion + dense MVS
- [Blender](https://www.blender.org/) **4.2+/5.x** — import, mesh coloring, camera animation, rendering
- [OpenMVS](https://github.com/cdcseacave/openMVS) *(optional)* — cleaner meshing
- [Brush](https://github.com/ArthurBrussee/brush) *(optional, for 3DGS)* — Rust/`wgpu` Gaussian-splatting trainer (**no CUDA/PyTorch required** — see notes)

**Hardware:** an NVIDIA GPU is strongly recommended (CUDA for COLMAP; Vulkan for Brush). Everything here is tuned to fit in **6 GB VRAM**; more VRAM lets you raise resolution/quality. ~25 GB free disk per project (intermediate data is large).

## Quick start

```bash
git clone https://github.com/imcmurray/video-to-3dgs.git
cd video-to-3dgs

# 1. install dependencies (Arch/EndeavourOS; adapt for your distro)
./setup.sh

# 2. point config.sh at your video + segment, then run the core pipeline
#    (edit VIDEO_URL, CLIP_START, CLIP_DURATION, FPS in config.sh first)
./run_all.sh

# 3. open the result
blender scene.blend
```

`run_all.sh` chains download → frames → COLMAP → Blender import. All parameters live in **`config.sh`** (one place to edit). Stages are skippable:

```bash
./run_all.sh --from colmap         # reuse existing frames, redo COLMAP onward
./run_all.sh --from blender        # just re-import an existing reconstruction
```

## The pipeline

```
                                  config.sh  (all parameters)
                                       │
  YouTube/local video ──01──► frames ──02──► COLMAP SfM+MVS ──03──► point cloud
                                                   │                + camera poses
                                                   ├──► Blender import ──► scene.blend
                                                   │      (cloud + animated camera + mesh)
                                                   │
                          ┌────────────────────────┴───────────────────────┐
                          ▼                                                 ▼
                 OpenMVS mesh (05/06)                            3D Gaussian Splat (08)
              colored from the dense cloud                         Brush → .ply + flythrough
                          │                                                 │
                          ▼                                                 ▼
                  mesh fly-through .mp4                            photoreal splat (SuperSplat)
```

| Script | Stage |
|---|---|
| `scripts/01_download.sh` | Download + trim the clip with `yt-dlp` |
| `scripts/02_extract_frames.sh` | Extract/downscale frames with `ffmpeg` |
| `scripts/03_colmap.sh` | COLMAP feature extraction → matching → sparse → dense → mesh |
| `scripts/blender_import.py` | COLMAP → Blender: colored cloud + **animated camera** + mesh |
| `scripts/blender_color_mesh.py` | Color a mesh from the dense cloud (KD-tree nearest point) |
| `scripts/blender_smooth_camera.py` | Bake a **steadicam** camera (Gaussian-smoothed handheld path) |
| `scripts/blender_render_flythrough.py` | Render the fly-through (PNG seq → MP4; `--time-scale` slow-mo) |
| `scripts/05_openmvs_texture.sh` | OpenMVS mesh from the COLMAP dense reconstruction |
| `scripts/07_aliked_pass.sh` | **"More data" pass**: ALIKED learned features + 2× frames |
| `scripts/08_brush_splat.sh` | Train a **3D Gaussian Splat** with Brush |

## Advanced: getting more out of your footage

### "More data" pass — ALIKED features (`07_aliked_pass.sh`)
COLMAP defaults to SIFT features. COLMAP 4.x also ships **ALIKED** (learned features) + **LightGlue** matching, which fire on low-texture surfaces (blank walls, pavement) that SIFT misses. Combined with a higher frame rate, this can **roughly double** the dense point count. In our reference clip: **1.16M → 2.30M points**, mesh faces **1.5M → 2.6M**.

### 3D Gaussian Splatting — the photoreal track (`08_brush_splat.sh`)
This is the output that crosses into "is this real?" territory. We use **[Brush](https://github.com/ArthurBrussee/brush)** rather than the usual PyTorch/CUDA 3DGS stack, because Brush is written in Rust on `wgpu`/**Vulkan** — **no CUDA toolkit, no PyTorch, no conda**. That makes it installable on bleeding-edge systems where the PyTorch CUDA stack won't build (see Gotchas). It reads COLMAP data directly and exports a standard `.ply`.

```bash
# trains a splat, exports .ply, renders held-out walk views to PNG for a flythrough
./scripts/08_brush_splat.sh
```

VRAM-safe defaults for 6 GB: `--max-resolution 1024 --max-splats 1200000 --sh-degree 2`.
Have more VRAM? Bump to `--max-resolution 1600 --max-splats 2000000 --sh-degree 3 --total-train-iters 30000` for a sharper result.

## What you can do with the splat

The trained splat is a **standard 3DGS `.ply`** — a portable, widely-supported format. A ready-made sample (the scene above, 1.8M gaussians) is attached to the [latest release](../../releases/latest) so you can try these without running the pipeline:

- **Fly through it in your browser** — drop the `.ply` into **[SuperSplat](https://superspl.at/)** (no install). Orbit, pan, and zoom around the scene live.
- **Clean & edit it** — the [SuperSplat editor](https://superspl.at/editor) lets you crop the bounding box, delete floaters/junk gaussians, recenter, and re-export — great for tidying up the edges.
- **Embed it on a website** — [PlayCanvas](https://playcanvas.com/) / SuperSplat publish, [gsplat.js](https://github.com/dylanebert/gsplat.js), [Spark](https://sparkjs.dev/), or `<model-viewer>`-style splat viewers. The `.ply` can be compressed (`.compressed.ply` / `.splat` / `.ksplat`) for fast web delivery.
- **Use it in a game engine** — [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) (Unity) or the Luma/XV3DGS plugins (Unreal) import 3DGS `.ply` directly.
- **Bring it into Blender** — community add-ons (e.g. KIRI Engine's *3DGS Render*) render splats inside Blender, so you can composite the splat with modeled geometry, lights, and a camera path.
- **Re-view it in Brush** — the `brush` GUI binary (`apps/brush-app`) opens the `.ply` for interactive inspection, on desktop or in a browser.
- **Share it** — it's just a file. Hand someone the `.ply` (or a SuperSplat link) and they can explore the place you walked through.

> Tip: splatting captures **view-dependent** appearance (reflections, sheen), so it looks best when you *move* — orbit around shiny/wet surfaces and watch them change.

## Tuning for your hardware

The single binding constraint is **VRAM**. Key knobs in `config.sh` / script env vars:

| Symptom | Fix |
|---|---|
| CUDA out-of-memory in dense MVS | lower `DENSE_MAX_IMAGE_SIZE` (1600 → 1280 → 1024) |
| ALIKED OOM | it caps feature extraction at 1024px by default; lower further if needed |
| Brush OOM (grows as splats densify) | lower `--max-resolution` / `--max-splats` / `--sh-degree` |
| Reconstruction has big holes | more frames (`FPS`), or re-walk/loop the area for coverage |
| Sparse/failed reconstruction | the clip may be too shaky/low-texture; try a different segment |

## Gotchas worth knowing (these cost us real time)

- **COLMAP 4.x on Arch:** run `pacman -Syu` first (partial-upgrade 404s); it needs `onnxruntime-cuda` which **conflicts** with `onnxruntime-cpu` — `--noconfirm` won't swap, so `pacman -Rdd onnxruntime-cpu` then install. `yay` chokes on a stale `.SRCINFO`; build with `makepkg -si` directly.
- **COLMAP vocab tree:** COLMAP switched FLANN→**faiss** (May 2025). Every public/AUR-bundled vocab tree is still legacy FLANN and **crashes** loop detection — so loop detection is disabled by default here.
- **Mapper fragments:** COLMAP can emit several `sparse/N` models; always pick the one with the **most registered images** (a tiny junk fragment can be `sparse/0`). `config.sh:pick_best_model` handles this.
- **OpenMVS photo-atlas texturing fails on sparse handheld footage** — the texture atlas ends up mostly black gaps and renders black. We instead keep OpenMVS's clean mesh and **color it from the dense point cloud** (`blender_color_mesh.py`), which is reliable.
- **Blender 5.x:** removed FFMPEG video output (we render PNG sequences + encode with system `ffmpeg`); "slotted actions" moved fcurves out of `Action.fcurves`.
- **3DGS without CUDA:** if your system has a too-new Python/CUDA for the PyTorch 3DGS ecosystem, **Brush sidesteps it entirely** (Vulkan).

## Limitations

Photogrammetry from a single handheld walk has inherent limits:
- **Scale & orientation are arbitrary** (SfM has no metric scale/gravity) — re-level/scale the whole scene via the `RECON_ROOT` empty in Blender.
- **Unseen surfaces can't be reconstructed** — sky, occluded areas, and regions the camera barely saw stay as holes (the mesh) or are weaker (the splat). More frames / re-walks fix coverage, not processing.
- **Moving objects** (other pedestrians, cars) smear; mask them out for cleaner results.

## Experimental: AI scene understanding & completion

The splat (and mesh) look great from where the camera walked, but **break down when you
look at angles the video never filmed** — there's no data there. `scripts/ai/` is an
experimental, **fully-local** stack that tackles this without cloud GPUs: it runs depth
(Depth-Anything) + semantic segmentation (SegFormer ADE20K) on your GPU via `onnxruntime`,
fuses every frame into a structured **scene model** (`scene.json` + a generated floor
plan — surfaces, corners, objects, water gaps), then **extends** the observed walls/ground
using planar/perspective geometry (not generation) and **merges the result into the splat**
(`splat_completed.ply`).

It's a research-grade proof of concept — coherent but rough. See
[`scripts/ai/README.md`](scripts/ai/README.md) for the pipeline, models, and honest limitations.

### The honest ceiling — what local *can't* do

This whole project runs locally on a 6 GB GPU with zero cloud. That's the point — and it
has a hard ceiling. **Reconstruction** (the splat, the mesh, plane-based completion) can
only show what the camera *actually saw*, plus coherent geometric extension. Making a
scene **photoreal where the camera never looked** is a fundamentally *generative* problem,
and the models that do it well (CAT3D / Difix3D+ / ViewCrafter class) need 16–24 GB VRAM and
the PyTorch-CUDA stack — they will not run on a small / bleeding-edge box.

So:
- **What you get locally:** a photoreal splat of the captured scene + *coherent* (not invented) completion. Genuinely strong for a short handheld clip.
- **To go further:** a one-time **rented GPU** ([`cloud/`](cloud/)) runs a full-quality CUDA splat *and* the generative completion that invents plausible unseen detail. Even then, generation fills the gaps *believably*, not *truthfully* — no tool recovers detail no camera captured.

## Credits

This pipeline stands entirely on open-source giants:
[COLMAP](https://colmap.github.io/) · [OpenMVS](https://github.com/cdcseacave/openMVS) · [Blender](https://www.blender.org/) · [Brush](https://github.com/ArthurBrussee/brush) · [yt-dlp](https://github.com/yt-dlp/yt-dlp) · [FFmpeg](https://ffmpeg.org/) · ALIKED & LightGlue (learned features/matching) · 3D Gaussian Splatting (Kerbl et al.).

## License

[MIT](LICENSE) © 2026 Ian McMurray

---

> ⚠️ **Only download/reconstruct video you have the rights to.** Respect the copyright and privacy of source footage and any people in it.
