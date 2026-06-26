#!/usr/bin/env python3
"""Show the completed scene: reconstructed mesh alone vs. mesh + extended ground + walls.
  blender --background scene_aliked.blend --python scripts/ai/blender_show_scene.py -- \
      --plies ai/complete/ext_ground.ply ai/complete/ext_walls.ply --before render/_b.png --after render/_a.png
"""
import bpy, sys, os, argparse
from mathutils import Vector


def args():
    a = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--plies", nargs="+", required=True)
    p.add_argument("--before", default="render/_b.png")
    p.add_argument("--after", default="render/_a.png")
    p.add_argument("--res", default="960x720")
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


def main():
    a = args(); scene = bpy.context.scene
    w, h = (int(x) for x in a.res.lower().split("x"))
    scene.render.resolution_x, scene.render.resolution_y = w, h
    scene.render.engine = 'BLENDER_EEVEE'; scene.render.image_settings.file_format = 'PNG'
    for n in ("SparseCloud", "DenseCloud"):
        o = bpy.data.objects.get(n)
        if o: o.hide_render = True

    added = []
    allpts = []
    for path in a.plies:
        before = set(bpy.data.objects)
        bpy.ops.wm.ply_import(filepath=os.path.abspath(path))
        obj = (set(bpy.data.objects) - before).pop(); obj.name = "ADD_" + os.path.basename(path)
        emit(obj); added.append(obj)
        allpts += [obj.matrix_world @ Vector(c) for c in obj.bound_box]

    # frame from an elevated 3/4 angle on the scene up-axis (~+Y)
    C = sum(allpts, Vector((0, 0, 0))) / len(allpts)
    r = max((p - C).length for p in allpts)
    cam_d = bpy.data.cameras.new("V"); cam = bpy.data.objects.new("V", cam_d)
    scene.collection.objects.link(cam)
    cam.location = C + Vector((r*0.9, r*0.8, r*0.9))
    cam.rotation_euler = (C - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene.camera = cam

    for o in added: o.hide_render = True
    scene.render.filepath = os.path.abspath(a.before); bpy.ops.render.render(write_still=True)
    print(f"  wrote {a.before}")
    for o in added: o.hide_render = False
    scene.render.filepath = os.path.abspath(a.after); bpy.ops.render.render(write_still=True)
    print(f"  wrote {a.after}")


if __name__ == "__main__":
    main()
