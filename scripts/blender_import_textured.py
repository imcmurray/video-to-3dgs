#!/usr/bin/env python3
"""
blender_import_textured.py — import the OpenMVS photo-textured OBJ into scene.blend,
then render a Tier-1 (vertex color) vs Tier-2 (photo texture) comparison from the
same camera/frame.

  blender --background scene.blend --python scripts/blender_import_textured.py -- \
      --obj openmvs/model.obj --frame 45 --res 1280x720 \
      --tier1 render/cmp_tier1.png --tier2 render/cmp_tier2.png --out scene.blend

Imports in RAW coords (forward_axis=Y, up_axis=Z → identity) so the OBJ aligns with
the camera and PLYs, which were imported without axis conversion.
"""
import bpy, sys, os, argparse


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--obj", required=True)
    p.add_argument("--frame", type=int, default=45)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--tier1", default="render/cmp_tier1.png")
    p.add_argument("--tier2", default="render/cmp_tier2.png")
    p.add_argument("--out", default="")
    return p.parse_args(argv)


def import_obj_raw(path):
    before = set(bpy.data.objects)
    # forward_axis=Y, up_axis=Z == no rotation (matches the PLY/camera frame)
    try:
        bpy.ops.wm.obj_import(filepath=path, forward_axis='Y', up_axis='Z')
    except TypeError:
        bpy.ops.wm.obj_import(filepath=path)   # very old API fallback
    return list(set(bpy.data.objects) - before)


def emissionize(objs):
    """Drive each material's texture through an Emission shader (shadeless) and
    force-load the atlas image. Photogrammetry textures bake real lighting into
    their pixels, so emission renders them faithfully regardless of mesh normals;
    the reload() fixes large atlases that EEVEE leaves unloaded (has_data False)."""
    mats = {s.material for o in objs for s in o.material_slots if s.material}
    for m in mats:
        if not m.use_nodes:
            continue
        nt = m.node_tree
        img = next((n.image for n in nt.nodes
                    if n.bl_idname == 'ShaderNodeTexImage' and n.image), None)
        if not img:
            continue
        img.reload()
        img.colorspace_settings.name = 'sRGB'
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        emit = nt.nodes.new('ShaderNodeEmission')
        tex = nt.nodes.new('ShaderNodeTexImage'); tex.image = img
        nt.links.new(tex.outputs['Color'], emit.inputs['Color'])
        nt.links.new(emit.outputs['Emission'], out.inputs['Surface'])
    print(f"  emission-rewired {len(mats)} material(s)")


def render_to(scene, path, samples):
    scene.render.image_settings.file_format = 'PNG'
    try:
        scene.eevee.taa_render_samples = samples
    except Exception:
        pass
    scene.render.filepath = os.path.abspath(path)
    bpy.ops.render.render(write_still=True)
    print(f"  wrote {path}")


def main():
    a = parse_args()
    scene = bpy.context.scene
    w, h = (int(x) for x in a.res.lower().split("x"))
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.frame_set(a.frame)

    # drop any stale textured import so re-runs don't pile up TexturedMesh.001…
    for o in [x for x in bpy.data.objects if x.name.startswith("TexturedMesh")]:
        bpy.data.objects.remove(o, do_unlink=True)

    root = bpy.data.objects.get("RECON_ROOT")
    textured = import_obj_raw(os.path.abspath(a.obj))
    if not textured:
        print("ERROR: OBJ import produced no objects"); sys.exit(1)
    for o in textured:
        if root:
            o.parent = root
        o.name = "TexturedMesh" if len(textured) == 1 else f"TexturedMesh_{o.name}"
    emissionize(textured)
    print(f"  imported {len(textured)} textured object(s)")

    poisson = bpy.data.objects.get("Mesh")
    clouds = [bpy.data.objects.get(n) for n in ("SparseCloud", "DenseCloud")]
    for o in clouds:                       # clouds out of both comparison shots
        if o:
            o.hide_render = True

    # --- Tier 1: Poisson vertex-color mesh ---
    for o in textured:
        o.hide_render = True
    if poisson:
        poisson.hide_render = False
    render_to(scene, a.tier1, a.samples)

    # --- Tier 2: OpenMVS photo-textured mesh ---
    for o in textured:
        o.hide_render = False
    if poisson:
        poisson.hide_render = True
    render_to(scene, a.tier2, a.samples)

    # leave the scene showing the textured mesh
    if poisson:
        poisson.hide_render = poisson.hide_viewport = True
    out = os.path.abspath(a.out) if a.out else bpy.data.filepath
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print(f"==> saved {out}")


if __name__ == "__main__":
    main()
