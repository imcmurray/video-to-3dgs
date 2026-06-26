#!/usr/bin/env python3
"""
blender_show_completion.py — top-down before/after of the ground completion:
the reconstructed mesh alone vs. the same scene + the AI-extended ground plane.

  blender --background scene_aliked.blend --python scripts/ai/blender_show_completion.py -- \
      --ground ai/complete/extended_ground.ply --before render/_before.png --after render/_after.png
"""
import bpy, sys, os, argparse, math
from mathutils import Vector


def args():
    a = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--ground", required=True)
    p.add_argument("--before", default="render/_before.png")
    p.add_argument("--after", default="render/_after.png")
    p.add_argument("--res", default="900x900")
    return p.parse_args(a)


def emission_from_vcol(obj):
    me = obj.data
    ca = me.color_attributes.active_color or (me.color_attributes[0] if len(me.color_attributes) else None)
    mat = bpy.data.materials.new("GroundEmit"); mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial'); em = nt.nodes.new('ShaderNodeEmission')
    if ca:
        vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = ca.name
        nt.links.new(vc.outputs['Color'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    me.materials.clear(); me.materials.append(mat)


def main():
    a = args()
    scene = bpy.context.scene
    w, h = (int(x) for x in a.res.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.engine = 'BLENDER_EEVEE'
    scene.render.image_settings.file_format = 'PNG'

    # hide clouds; keep the reconstructed mesh
    for n in ("SparseCloud", "DenseCloud"):
        o = bpy.data.objects.get(n)
        if o: o.hide_render = True
    recon = bpy.data.objects.get("Mesh")

    # import extended ground
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=os.path.abspath(a.ground))
    ground = (set(bpy.data.objects) - before).pop()
    ground.name = "ExtendedGround"
    emission_from_vcol(ground)

    # top-down ortho camera framing the ground (normal ≈ +Y → look down -Y)
    bb = [ground.matrix_world @ Vector(c) for c in ground.bound_box]
    xs = [p.x for p in bb]; zs = [p.z for p in bb]; ys = [p.y for p in bb]
    cx, cz = (min(xs)+max(xs))/2, (min(zs)+max(zs))/2
    cam_data = bpy.data.cameras.new("TopCam"); cam_data.type = 'ORTHO'
    cam_data.ortho_scale = 1.15 * max(max(xs)-min(xs), max(zs)-min(zs))
    cam = bpy.data.objects.new("TopCam", cam_data); scene.collection.objects.link(cam)
    cam.location = (cx, max(ys) + 15, cz)
    cam.rotation_euler = (-math.pi/2, 0, 0)
    scene.camera = cam

    # BEFORE: mesh only
    ground.hide_render = True
    scene.render.filepath = os.path.abspath(a.before)
    bpy.ops.render.render(write_still=True)
    print(f"  wrote {a.before}")

    # AFTER: + extended ground
    ground.hide_render = False
    scene.render.filepath = os.path.abspath(a.after)
    bpy.ops.render.render(write_still=True)
    print(f"  wrote {a.after}")


if __name__ == "__main__":
    main()
