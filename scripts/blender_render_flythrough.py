#!/usr/bin/env python3
"""
blender_render_flythrough.py — render the reconstructed camera walk to an MP4.

Blender 5.x dropped the built-in FFMPEG video muxer from render image_settings,
so we render a PNG sequence and encode it with the SYSTEM ffmpeg (on PATH).

  blender --background scene.blend --python scripts/blender_render_flythrough.py -- \
      --out render/flythrough.mp4 --samples 32 --res 1280x720

Renders frame_start..frame_end (the animated ReconCam) → render/frames/*.png → MP4.
"""
import bpy, sys, os, argparse, subprocess, shutil


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="render/flythrough.mp4")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--crf", type=int, default=18)        # x264 quality (lower=better)
    p.add_argument("--keep-frames", action="store_true") # keep the PNG sequence
    p.add_argument("--time-scale", type=float, default=1.0,
                   help="stretch camera timing to render true interpolated in-between "
                        "frames (e.g. 3 = 3x more frames, smooth slow motion)")
    return p.parse_args(argv)


def iter_fcurves(obj):
    """Yield an object's animation fcurves across Blender versions (legacy + slotted)."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return
    act = ad.action
    legacy = getattr(act, "fcurves", None)
    if legacy:
        yield from legacy
        return
    slot = getattr(ad, "action_slot", None)
    try:
        for layer in act.layers:
            for strip in layer.strips:
                cb = strip.channelbag(slot) if (slot and hasattr(strip, "channelbag")) else None
                if cb is None and getattr(strip, "channelbags", None):
                    cb = strip.channelbags[0]
                if cb:
                    yield from cb.fcurves
    except Exception as exc:
        print(f"  [warn] fcurve access failed: {exc}")


def retime_camera(scene, scale):
    """Spread the active camera's keyframes over `scale`x more frames so Blender
    interpolates true in-between viewpoints (smooth slow motion in a static scene)."""
    cam = scene.camera
    f0 = scene.frame_start
    for fc in iter_fcurves(cam):
        for kp in fc.keyframe_points:
            kp.co.x = f0 + (kp.co.x - f0) * scale
            kp.handle_left.x = f0 + (kp.handle_left.x - f0) * scale
            kp.handle_right.x = f0 + (kp.handle_right.x - f0) * scale
        fc.update()
    scene.frame_end = int(round(f0 + (scene.frame_end - f0) * scale))
    print(f"  retimed camera x{scale} → frames {f0}-{scene.frame_end}")


def main():
    a = parse_args()
    w, h = (int(x) for x in a.res.lower().split("x"))
    scene = bpy.context.scene
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100

    # EEVEE is fast and fine for clouds/meshes; raise samples for less noise.
    try:
        scene.eevee.taa_render_samples = a.samples
    except Exception:
        pass

    if a.time_scale != 1.0:
        retime_camera(scene, a.time_scale)

    out = os.path.abspath(a.out)
    out_dir = os.path.dirname(out) or "."
    frames_dir = os.path.join(out_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # --- 1. render PNG sequence -------------------------------------------------
    scene.render.image_settings.file_format = 'PNG'
    scene.render.filepath = os.path.join(frames_dir, "f_")   # → f_0001.png …
    print(f"==> Rendering frames {scene.frame_start}-{scene.frame_end} → {frames_dir}")
    bpy.ops.render.render(animation=True)

    # --- 2. encode with system ffmpeg ------------------------------------------
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("==> PNG sequence rendered, but ffmpeg not found on PATH — skipping encode.")
        return
    fps = scene.render.fps
    cmd = [
        ffmpeg, "-y",
        "-framerate", str(fps),
        "-start_number", str(scene.frame_start),
        "-i", os.path.join(frames_dir, "f_%04d.png"),
        # pad to even dims so yuv420p/H.264 is happy for any --res
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(a.crf),
        out,
    ]
    print("==> Encoding:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"==> wrote {out}")

    if not a.keep_frames:
        for f in os.listdir(frames_dir):
            if f.startswith("f_") and f.endswith(".png"):
                os.remove(os.path.join(frames_dir, f))
        try:
            os.rmdir(frames_dir)
        except OSError:
            pass


if __name__ == "__main__":
    main()
