# `scripts/ai/` — local AI scene understanding & completion (experimental)

A **local, no-cloud** stack that *understands* the captured scene and *completes* the
parts the video didn't see — so a Gaussian splat / mesh doesn't break down when you
look at unfilmed angles. Everything runs on a 6 GB GPU via `onnxruntime` (no
PyTorch/CUDA-toolkit dependency).

> ⚠️ **Experimental / research-grade.** This is a working proof of concept, not a
> polished tool. Results are coherent but rough — see "Honest limitations" below.

## The idea

A forward-walking video only sees surfaces from the front. Looking elsewhere, a splat
smears and a mesh shows holes — there's no data there. But **man-made scenes are
structurally regular**: walls are planes that continue, roads/floors are planes,
buildings are box-like. So we can *extend* observed surfaces using that structure
(perspective/plane geometry) instead of hallucinating — and we can build a structured
**scene model** to do it intelligently.

```
frames ─► DEPTH (Depth-Anything V2, ONNX) ──┐
       ─► SEMANTIC SEG (SegFormer ADE20K) ───┤─► metric-aligned, labelled 3D points
                                             │
   SCENE MANAGER ──────────────────────────► scene.json  (surfaces, corners, objects,
   (fuse all frames into one model)          │            water gaps) + floor-plan
                                             ▼
   COMPLETION (fit planes, extend to ────────► extended ground/walls, textured
   intersections, texture from frames)        from the real frames
                                             ▼
   SPLAT MERGE ──────────────────────────────► splat_completed.ply  (drop in SuperSplat)
```

## Pipeline & scripts

| Script | Role |
|---|---|
| `depth_infer.py` | Monocular **depth** per frame (Depth-Anything V2, ONNX/GPU) |
| `segment_infer.py` / `segment_batch.py` | **Semantic segmentation** (SegFormer ADE20K; `--size 512` for B0, `640` for B5) |
| `check_depth_alignment.py` | Verify mono-depth aligns to COLMAP's metric frame (feasibility gate) |
| `scene_manager.py` | **The scene manager** — fuse all frames → `scene.json` (surfaces, corners, objects, water-gaps) + `floorplan.png` |
| `complete_scene.py` | Fit + **extend** ground & walls (walls clipped to ground/other-wall intersections), texture from frames, emit completion as 3DGS `.ply` |
| `splat_merge.py` | Append the completion Gaussians into the trained splat → `splat_completed.ply` |
| `blender_make_walkable.py` | Assemble mesh + extensions + sky into a walkable `.blend` |
| `blender_show_*.py` | Before/after visualisations |

## Models (downloaded, not committed)

- **Depth:** [Depth-Anything-V2-Small (ONNX)](https://huggingface.co/onnx-community/depth-anything-v2-small) (~95 MB)
- **Segmentation:** [SegFormer-B0](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512) (15 MB, fast/coarse) or
  [SegFormer-B5](https://huggingface.co/Xenova/segformer-b5-finetuned-ade-640-640) (325 MB, far finer — recommended)

Put them in `ai/models/` (git-ignored). They auto-fit a 6 GB GPU.

## Quick run

```bash
# 1. segment frames (B5 recommended)
python3 scripts/ai/segment_batch.py --images colmap_hi/dense/images \
    --model ai/models/segformer_b5_ade20k.onnx --out ai/seg_hi --every 3 --size 640

# 2. build the structured scene model + floor plan
python3 scripts/ai/scene_manager.py            # -> ai/scene/scene.json + floorplan.png

# 3. extend ground+walls, emit completion gaussians
python3 scripts/ai/complete_scene.py           # -> ai/complete/completion_gaussians.ply

# 4. merge into the trained splat
python3 scripts/ai/splat_merge.py              # -> splat/splat_completed.ply  (open in SuperSplat)
```

## What works

- **Local perception**: depth + 150-class semantic segmentation on a 6 GB GPU, no cloud.
- **Metric alignment**: mono-depth snaps onto COLMAP's frame (R² ≈ 0.90).
- **Structured scene model**: multi-level horizontal surfaces (ground *and* raised decks/bridges), vertical walls with corners, 30+ object instances, plus a generated **floor plan**.
- **Wall-aware completion**: each wall is extended until it meets the ground or another wall (real corners, not a blob).
- **Splat completion**: extension surfaces become Gaussians merged into the trained splat.

## Honest limitations

- Completion is **geometric, not generative** — great for planar structure (walls, roads, floors), nothing for organic clutter (foliage) or genuinely unseen detail.
- Texture on extended surfaces is projected/mirror-tiled → **soft/repeating** away from observed regions.
- The scene model is only as good as the segmentation; rare/thin classes (bridges, water, railings) depend on the model (B5 ≫ B0) and may be mislabelled.
- Water channels that run along the footprint **edge** (not enclosed) aren't caught by the gap detector; sunken/height-based detection is a TODO.
- Splat-merge Gaussians are flat plates; verify in a viewer (SuperSplat) — orientation/scale may need a tweak.
