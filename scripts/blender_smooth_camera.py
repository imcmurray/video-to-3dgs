#!/usr/bin/env python3
"""
blender_smooth_camera.py — bake a smoothed "cinematic" camera from the recovered
handheld ReconCam, removing the walking bob/jitter while preserving the overall path.

  blender --background scene.blend --python scripts/blender_smooth_camera.py -- \
      --radius 5 --out scene.blend

How it works:
  * Sample the source camera's LOCAL transform at every frame (local = relative to
    RECON_ROOT, so smoothing survives any re-leveling you do later).
  * Smooth positions with a Gaussian-weighted moving average over ±radius frames.
  * Smooth rotations the same way, but first hemisphere-align the quaternions
    (negate any that point "the other way") so the average doesn't tumble, then
    nlerp (weighted sum + normalize).
  * Bake onto a new ReconCam_Smooth and make it the active scene camera. The
    original ReconCam is left untouched so you can A/B them.
"""
import bpy, sys, os, argparse, math
from mathutils import Vector, Quaternion


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="ReconCam", help="camera to smooth")
    p.add_argument("--name", default="ReconCam_Smooth")
    p.add_argument("--radius", type=int, default=5, help="smoothing window half-width (frames)")
    p.add_argument("--out", default="", help="blend to save (default: in place)")
    return p.parse_args(argv)


def gauss_weights(radius):
    sigma = max(radius / 2.0, 0.5)
    return [math.exp(-(d * d) / (2 * sigma * sigma)) for d in range(-radius, radius + 1)]


def smooth_locations(locs, radius, w):
    n = len(locs)
    out = []
    for i in range(n):
        acc = Vector((0, 0, 0)); wsum = 0.0
        for d in range(-radius, radius + 1):
            k = min(max(i + d, 0), n - 1)          # clamp at the ends
            wt = w[d + radius]
            acc += locs[k] * wt; wsum += wt
        out.append(acc / wsum)
    return out


def smooth_quats(quats, radius, w):
    # 1. hemisphere-align so neighbouring quats share a sign (no 180° flips)
    aligned = [quats[0].copy()]
    for i in range(1, len(quats)):
        q = quats[i].copy()
        if q.dot(aligned[-1]) < 0:
            q.negate()
        aligned.append(q)
    # 2. Gaussian nlerp
    n = len(aligned)
    out = []
    for i in range(n):
        acc = [0.0, 0.0, 0.0, 0.0]; wsum = 0.0
        ref = aligned[i]
        for d in range(-radius, radius + 1):
            k = min(max(i + d, 0), n - 1)
            q = aligned[k].copy()
            if q.dot(ref) < 0:                     # keep window on one hemisphere
                q.negate()
            wt = w[d + radius]
            acc[0] += q.w * wt; acc[1] += q.x * wt
            acc[2] += q.y * wt; acc[3] += q.z * wt
            wsum += wt
        q = Quaternion((acc[0], acc[1], acc[2], acc[3]))
        q.normalize()
        out.append(q)
    return out


def iter_fcurves(obj):
    """Yield an object's animation fcurves across Blender versions (legacy + slotted)."""
    ad = obj.animation_data
    if not ad or not ad.action:
        return
    act = ad.action
    legacy = getattr(act, "fcurves", None)          # Blender <=4.3
    if legacy:
        for fc in legacy:
            yield fc
        return
    slot = getattr(ad, "action_slot", None)         # Blender 4.4+/5.x slotted action
    try:
        for layer in act.layers:
            for strip in layer.strips:
                cb = strip.channelbag(slot) if (slot and hasattr(strip, "channelbag")) else None
                if cb is None and getattr(strip, "channelbags", None):
                    cb = strip.channelbags[0]
                if cb:
                    for fc in cb.fcurves:
                        yield fc
    except Exception as exc:
        print(f"  [warn] fcurve handle tuning skipped: {exc}")


def main():
    a = parse_args()
    scene = bpy.context.scene
    src = bpy.data.objects.get(a.source)
    if not src:
        print(f"ERROR: source camera '{a.source}' not found"); sys.exit(1)

    f0, f1 = scene.frame_start, scene.frame_end
    src.rotation_mode = 'QUATERNION'

    # --- sample the source path frame by frame ---
    locs, quats = [], []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        locs.append(src.location.copy())
        quats.append(src.rotation_quaternion.copy())

    w = gauss_weights(a.radius)
    s_locs = smooth_locations(locs, a.radius, w)
    s_quats = smooth_quats(quats, a.radius, w)

    # --- build the smoothed camera (reuse the source's lens/sensor) ---
    if a.name in bpy.data.objects:
        bpy.data.objects.remove(bpy.data.objects[a.name], do_unlink=True)
    cam = bpy.data.objects.new(a.name, src.data.copy())
    scene.collection.objects.link(cam)
    cam.parent = src.parent
    cam.rotation_mode = 'QUATERNION'

    for idx, f in enumerate(range(f0, f1 + 1)):
        cam.location = s_locs[idx]
        cam.rotation_quaternion = s_quats[idx]
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)

    # gentle bezier easing on the baked curves (keyframe_insert is BEZIER already,
    # this just sets AUTO_CLAMPED handles). fcurve access differs across Blender
    # versions — slotted actions in 4.4+/5.x — so iterate defensively.
    for fc in iter_fcurves(cam):
        for kp in fc.keyframe_points:
            kp.interpolation = 'BEZIER'
            kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'

    scene.camera = cam        # make the cinematic cam active for rendering
    print(f"==> baked {a.name} over frames {f0}-{f1} (radius={a.radius})")

    out = os.path.abspath(a.out) if a.out else bpy.data.filepath
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"==> saved {out}")


if __name__ == "__main__":
    main()
