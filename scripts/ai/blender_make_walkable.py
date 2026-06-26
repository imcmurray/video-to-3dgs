#!/usr/bin/env python3
"""
blender_make_walkable.py — assemble the completed, walkable scene:
  reconstructed mesh + AI-extended ground + walls + a sky dome, plus a 'WalkCam' that
  follows the recovered walk while panning to look around (so you see the completed
  surroundings, not just the forward view). Saves a .blend you can fly interactively.

  blender --background scene_aliked.blend --python scripts/ai/blender_make_walkable.py -- \
      --ground ai/complete/ext_ground.ply --walls ai/complete/ext_walls.ply --out scene_walk.blend
"""
import bpy, sys, os, argparse, math
import numpy as np
from mathutils import Vector, Matrix


def args():
    a = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--ground", required=True)
    p.add_argument("--walls", required=True)
    p.add_argument("--out", default="scene_walk.blend")
    p.add_argument("--yaw", type=float, default=0.6, help="look-around yaw amplitude (rad)")
    p.add_argument("--sweeps", type=float, default=2.5, help="how many left-right sweeps over the clip")
    return p.parse_args(a)


def emit(obj):
    me = obj.data
    ca = me.color_attributes.active_color or (me.color_attributes[0] if len(me.color_attributes) else None)
    m = bpy.data.materials.new("E"); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    o = nt.nodes.new('ShaderNodeOutputMaterial'); e = nt.nodes.new('ShaderNodeEmission')
    if ca:
        vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = ca.name
        nt.links.new(vc.outputs['Color'], e.inputs['Color'])
    nt.links.new(e.outputs['Emission'], o.inputs['Surface'])
    me.materials.clear(); me.materials.append(m)


def import_ply(path, root):
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=os.path.abspath(path))
    obj = (set(bpy.data.objects) - before).pop()
    obj.name = os.path.splitext(os.path.basename(path))[0]
    emit(obj)
    if root: obj.parent = root
    return obj


def add_sky():
    w = bpy.data.worlds.new("Sky") if not bpy.context.scene.world else bpy.context.scene.world
    bpy.context.scene.world = w; w.use_nodes = True
    nt = w.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputWorld'); bg = nt.nodes.new('ShaderNodeBackground')
    try:
        sky = nt.nodes.new('ShaderNodeTexSky'); sky.sky_type = 'NISHITA'
        sky.sun_elevation = math.radians(35); sky.sun_rotation = math.radians(40)
        nt.links.new(sky.outputs['Color'], bg.inputs['Color'])
    except Exception:
        bg.inputs['Color'].default_value = (0.45, 0.62, 0.85, 1)
    bg.inputs['Strength'].default_value = 1.0
    nt.links.new(bg.outputs['Background'], out.inputs['Surface'])


def ground_up(obj):
    vs = np.array([v.co for v in obj.data.vertices])
    c = vs.mean(0); _, _, Vt = np.linalg.svd(vs - c, full_matrices=False)
    n = Vt[2]
    return Vector(n if n[1] > 0 else -n).normalized()


def main():
    a = args()
    scene = bpy.context.scene
    root = bpy.data.objects.get("RECON_ROOT")
    for n in ("SparseCloud", "DenseCloud"):
        o = bpy.data.objects.get(n)
        if o: o.hide_render = o.hide_viewport = True

    import_ply(a.ground, root)
    import_ply(a.walls, root)
    add_sky()

    # Inherit the (correct, upright) orientation from the recovered walk camera, and
    # add the look-around purely as a LOCAL yaw/pitch offset — no fragile up-vector math.
    src = bpy.data.objects.get("ReconCam_Smooth") or bpy.data.objects.get("ReconCam")
    f0, f1 = scene.frame_start, scene.frame_end
    mats = []
    for f in range(f0, f1 + 1):
        scene.frame_set(f); mats.append(src.matrix_world.copy())
    N = len(mats)

    cam_d = bpy.data.cameras.new("WalkCam"); cam_d.lens = src.data.lens if src.data else 35
    cam = bpy.data.objects.new("WalkCam", cam_d); scene.collection.objects.link(cam)
    cam.rotation_mode = 'XYZ'

    period = max(N / a.sweeps, 1)
    for i, f in enumerate(range(f0, f1 + 1)):
        yaw = a.yaw * math.sin(2*math.pi*i/period)             # pan left/right (camera-local)
        pitch = 0.12 * math.sin(2*math.pi*i/period/2)           # gentle up/down
        offset = Matrix.Rotation(yaw, 4, 'Y') @ Matrix.Rotation(pitch, 4, 'X')
        cam.matrix_world = mats[i] @ offset
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)

    scene.camera = cam
    scene.render.engine = 'BLENDER_EEVEE'
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(a.out))
    print(f"==> walkable scene saved: {a.out}  (camera 'WalkCam', {N} frames)")


if __name__ == "__main__":
    main()
