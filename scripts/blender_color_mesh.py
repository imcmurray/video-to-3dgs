#!/usr/bin/env python3
"""
blender_color_mesh.py — color the clean OpenMVS mesh from the dense point cloud.

OpenMVS's photo-texture atlas had a UV↔atlas registration problem on this sparse
handheld footage (face UVs landed in the atlas's black inter-chip gaps ~85% of the
time, rendering black). Rather than fight the atlas, we keep OpenMVS's *cleaner mesh*
(less ballooning than Poisson) and assign each vertex the colour of its nearest dense
cloud point — vertex colours render reliably (shadeless emission), no UV/atlas issues.

  blender --background scene.blend --python scripts/blender_color_mesh.py -- \
      --mesh TexturedMesh --cloud DenseCloud --still render/cmp_tier2.png --frame 45 --out scene.blend
"""
import bpy, sys, os, argparse
from mathutils import kdtree


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--mesh", default="TexturedMesh")
    p.add_argument("--import-ply", default="", help="replace --mesh with this PLY first (e.g. the full-res OpenMVS mesh)")
    p.add_argument("--cloud", default="DenseCloud")
    p.add_argument("--still", default="")
    p.add_argument("--frame", type=int, default=45)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--out", default="")
    return p.parse_args(argv)


def main():
    a = parse_args()
    scene = bpy.context.scene

    # Optionally swap in a fresh mesh from PLY (raw coords, matches camera frame).
    if a.import_ply:
        root = bpy.data.objects.get("RECON_ROOT")
        for o in [x for x in bpy.data.objects if x.name == a.mesh]:
            bpy.data.objects.remove(o, do_unlink=True)
        before = set(bpy.data.objects)
        bpy.ops.wm.ply_import(filepath=os.path.abspath(a.import_ply))
        new = (set(bpy.data.objects) - before).pop()
        new.name = a.mesh
        if root:
            new.parent = root
        print(f"  imported {a.mesh} from {os.path.basename(a.import_ply)} "
              f"({len(new.data.vertices)} verts)")

    mesh = bpy.data.objects.get(a.mesh)
    cloud = bpy.data.objects.get(a.cloud)
    if not mesh or not cloud:
        print(f"ERROR: need both '{a.mesh}' and '{a.cloud}'"); sys.exit(1)

    cm = cloud.data
    cattr = cm.color_attributes.active_color or cm.color_attributes[0]
    print(f"  cloud '{a.cloud}': {len(cm.vertices)} pts, colour attr '{cattr.name}'")

    # KD-tree of dense points in WORLD space
    mw = cloud.matrix_world
    kd = kdtree.KDTree(len(cm.vertices))
    for i, v in enumerate(cm.vertices):
        kd.insert(mw @ v.co, i)
    kd.balance()

    # assign nearest-point colour to each mesh vertex
    me = mesh.data
    existing = me.color_attributes.get("Col")
    if existing:
        me.color_attributes.remove(existing)
    col = me.color_attributes.new(name="Col", type='BYTE_COLOR', domain='POINT')
    mmw = mesh.matrix_world
    cdata = cattr.data
    for i, v in enumerate(me.vertices):
        _, idx, _ = kd.find(mmw @ v.co)
        col.data[i].color = cdata[idx].color
    print(f"  coloured {len(me.vertices)} mesh verts from nearest dense points")

    # shadeless emission material from the vertex colour
    mat = bpy.data.materials.get("MeshFromCloud") or bpy.data.materials.new("MeshFromCloud")
    mat.use_nodes = True
    nt = mat.node_tree; nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    emit = nt.nodes.new('ShaderNodeEmission')
    vc = nt.nodes.new('ShaderNodeVertexColor'); vc.layer_name = "Col"
    nt.links.new(vc.outputs['Color'], emit.inputs['Color'])
    nt.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    me.materials.clear(); me.materials.append(mat)

    # this mesh is the star; hide Poisson + clouds
    for n in ("Mesh", "SparseCloud", "DenseCloud"):
        o = bpy.data.objects.get(n)
        if o:
            o.hide_render = o.hide_viewport = True
    mesh.hide_render = mesh.hide_viewport = False

    if a.still:
        w, h = (int(x) for x in a.res.lower().split("x"))
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.frame_set(a.frame)
        scene.render.engine = 'BLENDER_EEVEE'
        try:
            scene.eevee.taa_render_samples = a.samples
        except Exception:
            pass
        scene.render.image_settings.file_format = 'PNG'
        scene.render.filepath = os.path.abspath(a.still)
        bpy.ops.render.render(write_still=True)
        print(f"  wrote {a.still}")

    out_path = os.path.abspath(a.out) if a.out else bpy.data.filepath
    bpy.ops.wm.save_as_mainfile(filepath=out_path)
    print(f"==> saved {out_path}")


if __name__ == "__main__":
    main()
