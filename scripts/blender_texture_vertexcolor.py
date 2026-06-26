#!/usr/bin/env python3
"""
blender_texture_vertexcolor.py — Tier-1 "texturing": give the Poisson mesh a
material that reads its baked per-vertex colors, add basic lighting, and hide the
point clouds so the colored surface is the star. No external tools required.

  blender --background scene.blend --python scripts/blender_texture_vertexcolor.py -- --out scene.blend
"""
import bpy, sys, os, argparse


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", default="Mesh")
    p.add_argument("--out", default="")
    p.add_argument("--show-clouds", action="store_true", help="keep point clouds visible in render")
    return p.parse_args(argv)


def main():
    a = parse_args()
    scene = bpy.context.scene
    obj = bpy.data.objects.get(a.mesh)
    if not obj:
        print(f"ERROR: object '{a.mesh}' not found"); sys.exit(1)
    me = obj.data

    # --- find the imported color attribute (PLY red/green/blue) ---
    cattrs = me.color_attributes
    if not len(cattrs):
        print("ERROR: mesh has no color attribute — was it the Poisson mesh?"); sys.exit(1)
    cname = (cattrs.active_color or cattrs[0]).name
    print(f"  using color attribute: '{cname}'  ({len(me.vertices)} verts)")

    # --- matte material driven by vertex color (true-to-scan: no fake specular) ---
    mat = bpy.data.materials.get("MeshVertexColor") or bpy.data.materials.new("MeshVertexColor")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = cname
    nt.links.new(vc.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 1.0
    for key in ('Specular IOR Level', 'Specular'):     # input renamed across versions
        if key in bsdf.inputs:
            bsdf.inputs[key].default_value = 0.0
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
    me.materials.clear(); me.materials.append(mat)

    # --- lighting: a sun + soft ambient world so the color reads with shading ---
    if not any(o.type == 'LIGHT' for o in scene.objects):
        sd = bpy.data.lights.new('Sun', 'SUN'); sd.energy = 3.0
        so = bpy.data.objects.new('Sun', sd)
        scene.collection.objects.link(so)
        so.rotation_euler = (0.6, 0.2, 0.3)
    world = scene.world or bpy.data.worlds.new('World'); scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get('Background')
    if bg:
        bg.inputs['Color'].default_value = (0.25, 0.25, 0.27, 1.0)
        bg.inputs['Strength'].default_value = 0.6

    # --- spotlight the mesh: hide the clouds in render unless asked otherwise ---
    if not a.show_clouds:
        for n in ('SparseCloud', 'DenseCloud'):
            o = bpy.data.objects.get(n)
            if o:
                o.hide_render = True
                o.hide_viewport = True

    out_path = os.path.abspath(a.out) if a.out else bpy.data.filepath
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    print(f"==> saved {out_path}")


if __name__ == "__main__":
    main()
