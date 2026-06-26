#!/usr/bin/env python3
"""
blender_fix_texture_material.py — make the OpenMVS textured mesh render correctly.

The photogrammetry texture already has real-world lighting baked into its pixels, so
shading it with a lamp double-lights it — and the OpenMVS mesh's inconsistent normals
made the lit side fall into shadow (near-black render). Fix: drive the texture through
an EMISSION shader (shadeless), so it renders exactly as captured, normals irrelevant.

  blender --background scene.blend --python scripts/blender_fix_texture_material.py -- \
      --image openmvs/model_material_00_map_Kd.jpg --still render/cmp_tier2.png --frame 45
"""
import bpy, sys, os, argparse


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True, help="OpenMVS texture atlas jpg")
    p.add_argument("--prefix", default="TexturedMesh", help="object name prefix")
    p.add_argument("--still", default="", help="optional: re-render this PNG")
    p.add_argument("--frame", type=int, default=45)
    p.add_argument("--res", default="1280x720")
    p.add_argument("--samples", type=int, default=48)
    return p.parse_args(argv)


def emissionize(mat, image):
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    emit = nt.nodes.new('ShaderNodeEmission')
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = image
    try:
        image.colorspace_settings.name = 'sRGB'
    except Exception:
        pass
    nt.links.new(tex.outputs['Color'], emit.inputs['Color'])
    nt.links.new(emit.outputs['Emission'], out.inputs['Surface'])


def main():
    a = parse_args()
    img = bpy.data.images.load(os.path.abspath(a.image), check_existing=True)

    objs = [o for o in bpy.data.objects if o.name.startswith(a.prefix)]
    if not objs:
        print(f"ERROR: no objects with prefix '{a.prefix}'"); sys.exit(1)
    mats = set()
    for o in objs:
        o.hide_render = o.hide_viewport = False
        for slot in o.material_slots:
            if slot.material:
                mats.add(slot.material)
    for m in mats:
        emissionize(m, img)
    print(f"  emission-rewired {len(mats)} material(s) on {len(objs)} object(s)")

    # keep the Poisson mesh out of the way
    poisson = bpy.data.objects.get("Mesh")
    if poisson:
        poisson.hide_render = poisson.hide_viewport = True

    if a.still:
        scene = bpy.context.scene
        w, h = (int(x) for x in a.res.lower().split("x"))
        scene.render.resolution_x, scene.render.resolution_y = w, h
        scene.frame_set(a.frame)
        try:
            scene.eevee.taa_render_samples = a.samples
        except Exception:
            pass
        scene.render.image_settings.file_format = 'PNG'
        scene.render.filepath = os.path.abspath(a.still)
        bpy.ops.render.render(write_still=True)
        print(f"  wrote {a.still}")

    bpy.ops.wm.save_as_mainfile(filepath=bpy.data.filepath)
    print(f"==> saved {bpy.data.filepath}")


if __name__ == "__main__":
    main()
