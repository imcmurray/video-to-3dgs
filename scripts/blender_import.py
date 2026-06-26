#!/usr/bin/env python3
"""
blender_import.py — import a COLMAP reconstruction into Blender:
  * sparse colored point cloud (from points3D.txt)
  * dense point cloud + mesh (from dense/*.ply) if present
  * the camera, animated frame-by-frame along the reconstructed walk

Run headless:
  blender --background --python scripts/blender_import.py -- \
      --sparse colmap/sparse/0 \
      --dense-ply colmap/dense/fused.ply \
      --mesh-ply  colmap/dense/meshed-poisson.ply \
      --output    scene.blend

Coordinate conversion (the bit everyone gets wrong):
  COLMAP stores WORLD->CAMERA as quaternion q + translation t, with a camera frame
  of x-right / y-DOWN / z-FORWARD. Blender's camera is x-right / y-UP / z-BACKWARD.
  So:  R_c2w = R(q)^T ,  center C = -R(q)^T @ t ,  and we right-multiply R_c2w by
  F = diag(1,-1,-1) to flip into Blender's camera convention. Point positions stay
  in COLMAP's world frame as-is (cameras and points share that frame, so it's
  self-consistent — we just bolt a RECON_ROOT empty on top so you can re-level it).
"""
import bpy, sys, os, argparse
from mathutils import Quaternion, Vector, Matrix

# Blender's camera convention flip (x stays, y & z negate).
CAM_FLIP = Matrix(((1, 0, 0), (0, -1, 0), (0, 0, -1)))


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--sparse", required=True, help="dir with cameras.txt/images.txt/points3D.txt")
    p.add_argument("--dense-ply", default="")
    p.add_argument("--mesh-ply", default="")
    p.add_argument("--output", required=True, help="path to save .blend")
    p.add_argument("--point-radius", type=float, default=0.015)
    return p.parse_args(argv)


def clean_scene():
    """Remove the default cube/camera/light for a clean import."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def make_root():
    root = bpy.data.objects.new("RECON_ROOT", None)  # empty
    root.empty_display_size = 1.0
    bpy.context.scene.collection.objects.link(root)
    return root


# ---------------------------------------------------------------------------
# Sparse colored point cloud
# ---------------------------------------------------------------------------
def read_points3D(path):
    pts, cols = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            pts.append((float(e[1]), float(e[2]), float(e[3])))
            cols.append((int(e[4]), int(e[5]), int(e[6])))
    return pts, cols


def build_point_cloud(name, pts, cols, root, mat, radius):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(pts, [], [])
    mesh.update()
    # Per-point color attribute (BYTE_COLOR on the POINT domain).
    ca = mesh.color_attributes.new(name="Col", type='BYTE_COLOR', domain='POINT')
    for i, (r, g, b) in enumerate(cols):
        ca.data[i].color = (r / 255.0, g / 255.0, b / 255.0, 1.0)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.parent = root
    add_pointcloud_geonodes(obj, mat, radius)
    return obj


def add_pointcloud_geonodes(obj, mat, radius):
    """Geometry Nodes: Mesh->Points so the verts actually render as colored dots."""
    try:
        ng = bpy.data.node_groups.new(obj.name + "_GN", 'GeometryNodeTree')
        ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
        ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
        nin = ng.nodes.new('NodeGroupInput')
        nout = ng.nodes.new('NodeGroupOutput')
        m2p = ng.nodes.new('GeometryNodeMeshToPoints')
        m2p.inputs['Radius'].default_value = radius
        smat = ng.nodes.new('GeometryNodeSetMaterial')
        smat.inputs['Material'].default_value = mat
        ng.links.new(nin.outputs[0], m2p.inputs['Mesh'])
        ng.links.new(m2p.outputs['Points'], smat.inputs['Geometry'])
        ng.links.new(smat.outputs['Geometry'], nout.inputs[0])
        mod = obj.modifiers.new("PointCloud", 'NODES')
        mod.node_group = ng
    except Exception as exc:  # older/newer API — non-fatal, verts still import
        print(f"  [warn] geometry-nodes point setup skipped: {exc}")


def vertex_color_material(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    col = nt.nodes.new("ShaderNodeVertexColor")
    col.layer_name = "Col"
    nt.links.new(col.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Camera intrinsics + animated extrinsics
# ---------------------------------------------------------------------------
def read_first_camera(path):
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            e = line.split()
            return {"w": int(e[2]), "h": int(e[3]),
                    "fx": float(e[4])}  # PARAMS[0] = fx for OPENCV/PINHOLE/SIMPLE_*
    return None


def read_images(path):
    """Return list of (name, quat(w,x,y,z), t) sorted by frame name == time order."""
    poses = []
    with open(path) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    # Two lines per image: pose line, then 2D-points line (skip the latter).
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        q = (float(e[1]), float(e[2]), float(e[3]), float(e[4]))
        t = (float(e[5]), float(e[6]), float(e[7]))
        name = e[9]
        poses.append((name, q, t))
    poses.sort(key=lambda p: p[0])
    return poses


def build_camera(poses, intr, root):
    cam_data = bpy.data.cameras.new("ReconCam")
    if intr:                                   # match real focal length → correct FOV
        sensor = 36.0
        cam_data.sensor_width = sensor
        cam_data.lens = intr["fx"] / intr["w"] * sensor
    cam = bpy.data.objects.new("ReconCam", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.parent = root
    cam.rotation_mode = 'QUATERNION'
    bpy.context.scene.camera = cam

    for frame_idx, (_name, q, t) in enumerate(poses, start=1):
        R_wc = Quaternion(q).to_matrix()       # world -> camera
        R_cw = R_wc.transposed()               # camera -> world
        C = -1.0 * (R_cw @ Vector(t))          # camera center in world
        M = (R_cw @ CAM_FLIP).to_4x4()         # apply Blender camera flip
        M.translation = C
        cam.matrix_world = M
        cam.keyframe_insert("location", frame=frame_idx)
        cam.keyframe_insert("rotation_quaternion", frame=frame_idx)

    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = len(poses)
    print(f"  camera animated over {len(poses)} frames")
    return cam


# ---------------------------------------------------------------------------
def import_ply(path, name, root):
    """Import a PLY, tolerating missing / empty / unreadable files (never fatal)."""
    if not path or not os.path.isfile(path):
        return None
    if os.path.getsize(path) < 1024:                  # empty/degenerate PLY guard
        print(f"  [warn] {os.path.basename(path)} is empty — skipping {name} "
              f"(usually means the dense cloud was too thin to mesh)")
        return None
    before = set(bpy.data.objects)
    try:
        bpy.ops.wm.ply_import(filepath=path)          # Blender 4.x / 5.x
    except Exception as exc:
        print(f"  [warn] could not import {name} ({os.path.basename(path)}): {exc}")
        return None
    new = set(bpy.data.objects) - before
    if not new:
        print(f"  [warn] {name}: importer added no object — skipping")
        return None
    obj = new.pop()
    obj.name = name
    obj.parent = root
    print(f"  imported {name} from {os.path.basename(path)}")
    return obj


def main():
    a = parse_args()
    clean_scene()
    root = make_root()

    mat = vertex_color_material("PointColor")
    pts, cols = read_points3D(os.path.join(a.sparse, "points3D.txt"))
    build_point_cloud("SparseCloud", pts, cols, root, mat, a.point_radius)
    print(f"  sparse cloud: {len(pts)} points")

    import_ply(a.dense_ply, "DenseCloud", root)
    import_ply(a.mesh_ply, "Mesh", root)

    intr = read_first_camera(os.path.join(a.sparse, "cameras.txt"))
    poses = read_images(os.path.join(a.sparse, "images.txt"))
    build_camera(poses, intr, root)

    # Sensible viewport/render defaults.
    scene = bpy.context.scene
    scene.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in \
        [i.identifier for i in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE'
    scene.render.fps = 24

    bpy.ops.wm.save_as_mainfile(filepath=a.output)
    print(f"==> saved {a.output}")


if __name__ == "__main__":
    main()
