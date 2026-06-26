# `cloud/` — crossing the local ceiling on a rented GPU

Some things **cannot** run on a 6 GB / Python-3.14 / CUDA-13 machine: the proper
PyTorch-CUDA Gaussian-splat trainers, and especially the **generative** models that
invent photoreal detail for areas the camera never saw. This kit makes those runnable
on a **rented GPU**, then you bring the result back.

> Honest framing: **Track A is a reliable win. Track B is the experimental frontier.**

## What you get

| Track | What it does | Reliability |
|---|---|---|
| **A — full-quality CUDA splat** | Re-train the splat at *full* resolution, uncapped splats, on a 24 GB GPU (nerfstudio / `splatfacto-big`). Noticeably sharper than the 6 GB Brush splat. | ✅ reliable, ~30–60 min |
| **B — generative completion** | Render viewpoints the video never saw → a **diffusion model hallucinates plausible photoreal content** → re-distill into the splat (the CAT3D / Difix3D+ / ViewCrafter idea). This is the *only* path to "walk anywhere and it looks real." | ⚠️ experimental, research code, hours |

## Cost & hardware

- A **24 GB GPU** (RTX 4090 / A10 / A100) on [RunPod](https://runpod.io) or [Vast.ai](https://vast.ai): **~$0.40–1.00/hr**.
- Track A alone: roughly **$1–2** total. Track B: a few hours of GPU time + checkpoint downloads.
- Pick a template like **"PyTorch 2.x / CUDA 12.1, Ubuntu 22.04."**

## Steps

```bash
# --- locally: bundle the data the cloud needs ---
./cloud/package_for_cloud.sh          # -> cloud/video-to-3dgs-cloud-data.tar
scp cloud/video-to-3dgs-cloud-data.tar  user@<cloud-ip>:~/

# --- on the rented box ---
tar -xf video-to-3dgs-cloud-data.tar           # unpacks colmap_hi/ , splat/ , ai/
bash setup_cloud.sh                            # CUDA 3DGS + generative stack (one-time)
bash cloud/run_cloud.sh                         # Track A (full-quality splat)
RUN_GENERATIVE=1 bash cloud/run_cloud.sh        # + Track B (experimental completion)

# --- bring it back ---
scp user@<cloud-ip>:~/out_splat/*.ply  ./       # open in SuperSplat
```

## Honest expectations

- **Track A** gives you a cleaner, sharper splat of the *captured* scene — a real, dependable upgrade over the VRAM-constrained local one. It does **not** add unseen content.
- **Track B** is where "complete, walk-anywhere, photoreal" actually lives — but it's *generation*: the model **invents** what's behind that wall. It'll be plausible and coherent, not ground truth, and the research tooling (ViewCrafter / Difix3D+ / CAT3D) is fast-moving and finicky. Treat it as an experiment, not a button.
- Even on cloud, you can't recover detail that **no camera ever captured** — generation fills it *believably*, not *truthfully*. That's the real nature of the goal.

> These scripts are **templates** — written against the tools as of this project, untested
> on a live cloud box. Expect to consult each tool's README for the current CLI.
