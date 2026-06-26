#!/usr/bin/env python3
"""
complete_ground.py — first scene-completion PoC: extend the ground/road plane past
where the video looked, using the segmented dense cloud + a fitted plane (perspective
completion, no generation).

Pipeline:
  1. label dense points by projecting them into segmented frames (majority vote)
  2. keep the 'ground' points (road/sidewalk/floor/earth/path/grass)
  3. RANSAC-fit a metric plane to them
  4. extend the plane well past the observed extent → a grid mesh
  5. colour the extension from the nearest real ground point (KD-tree) so it blends

  python3 scripts/ai/complete_ground.py --dense colmap_hi/dense/fused.ply \
      --model-dir colmap_hi/dense/sparse --seg ai/seg_hi --out ai/complete
"""
import os, glob, argparse
import numpy as np
from scipy.spatial import cKDTree

GROUND = {3, 6, 9, 11, 13, 29, 52, 91, 94}   # floor road grass sidewalk earth field path dirttrack land


def quat2mat(qw, qx, qy, qz):
    n = np.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz = qw/n,qx/n,qy/n,qz/n
    return np.array([[1-2*(qy*qy+qz*qz),2*(qx*qy-qz*qw),2*(qx*qz+qy*qw)],
                     [2*(qx*qy+qz*qw),1-2*(qx*qx+qz*qz),2*(qy*qz-qx*qw)],
                     [2*(qx*qz-qy*qw),2*(qy*qz+qx*qw),1-2*(qx*qx+qy*qy)]], np.float64)


def read_ply(path):
    with open(path, "rb") as f:
        assert f.readline().strip() == b"ply"
        fmt = f.readline().strip()
        props, n = [], 0
        while True:
            ln = f.readline().strip()
            if ln.startswith(b"element vertex"): n = int(ln.split()[2])
            elif ln.startswith(b"property"):
                t, nm = ln.split()[1], ln.split()[2].decode()
                props.append((nm, {b"float":"<f4", b"uchar":"u1", b"double":"<f8"}[t]))
            elif ln == b"end_header": break
        dt = np.dtype([(nm, t) for nm, t in props])
        data = np.frombuffer(f.read(dt.itemsize*n), dt, n)
    xyz = np.stack([data["x"], data["y"], data["z"]], 1).astype(np.float64)
    rgb = np.stack([data["red"], data["green"], data["blue"]], 1).astype(np.uint8)
    return xyz, rgb


def write_ply(path, xyz, rgb, faces=None):
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if faces is not None:
            f.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        if faces is not None:
            for fc in faces:
                f.write(f"3 {fc[0]} {fc[1]} {fc[2]}\n")


def load_cameras(model_dir):
    with open(os.path.join(model_dir, "cameras.txt")) as f:
        for l in f:
            if l.startswith("#") or not l.strip(): continue
            e = l.split(); fx, fy, cx, cy = map(float, e[4:8]); W, H = int(e[2]), int(e[3])
            return fx, fy, cx, cy, W, H
    raise RuntimeError("no camera")


def load_poses(model_dir):
    poses = {}
    with open(os.path.join(model_dir, "images.txt")) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        R = quat2mat(*map(float, e[1:5])); t = np.array(list(map(float, e[5:8])))
        poses[e[9]] = (R, t)
    return poses


def ransac_plane(P, thresh=0.05, iters=500, seed=0):
    rng = np.random.default_rng(seed)
    best_in, best = None, None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1]-s[0], s[2]-s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; d = -n @ s[0]
        dist = np.abs(P @ n + d)
        inl = dist < thresh
        if best_in is None or inl.sum() > best_in.sum():
            best_in, best = inl, (n, d)
    # refit on inliers (least squares)
    Q = P[best_in]; c = Q.mean(0)
    _, _, Vt = np.linalg.svd(Q - c, full_matrices=False); n = Vt[2]; d = -n @ c
    return n, d, best_in


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dense", default="colmap_hi/dense/fused.ply")
    ap.add_argument("--model-dir", default="colmap_hi/dense/sparse")
    ap.add_argument("--seg", default="ai/seg_hi")
    ap.add_argument("--out", default="ai/complete")
    ap.add_argument("--subsample", type=int, default=600000)
    ap.add_argument("--extend", type=float, default=1.8, help="extent multiplier beyond observed")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    from PIL import Image

    xyz, rgb = read_ply(args.dense)
    if len(xyz) > args.subsample:
        idx = np.linspace(0, len(xyz)-1, args.subsample).astype(int)
        xyz, rgb = xyz[idx], rgb[idx]
    print(f"  cloud: {len(xyz)} points")

    fx, fy, cx, cy, W, H = load_cameras(args.model_dir)
    poses = load_poses(args.model_dir)
    segs = {os.path.basename(p).replace("_classes.png", ""): p
            for p in glob.glob(os.path.join(args.seg, "*_classes.png"))}
    print(f"  projecting into {len(segs)} segmented frames…")

    g_votes = np.zeros(len(xyz), np.int32)
    seen = np.zeros(len(xyz), np.int32)
    for stem, segpath in segs.items():
        name = stem + ".jpg"
        if name not in poses: continue
        R, t = poses[name]
        Pc = xyz @ R.T + t                      # to camera
        z = Pc[:, 2]
        front = z > 1e-3
        u = (fx*Pc[:, 0]/np.where(front, z, 1) + cx)
        v = (fy*Pc[:, 1]/np.where(front, z, 1) + cy)
        vis = front & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        cls = np.asarray(Image.open(segpath))
        ui, vi = u[vis].astype(int), v[vis].astype(int)
        c = cls[vi, ui]
        seen[vis] += 1
        gnd = np.isin(c, list(GROUND))
        idxvis = np.where(vis)[0]
        g_votes[idxvis[gnd]] += 1

    ground = (seen >= 2) & (g_votes >= 0.5*np.maximum(seen, 1))
    Pg, Cg = xyz[ground], rgb[ground]
    print(f"  ground points: {ground.sum()} ({100*ground.sum()/len(xyz):.1f}%)")
    if ground.sum() < 500:
        print("  too few ground points — aborting"); return
    write_ply(f"{args.out}/ground_points.ply", Pg, Cg)

    n, d, inl = ransac_plane(Pg)
    print(f"  plane: n=({n[0]:.3f},{n[1]:.3f},{n[2]:.3f}) d={d:.3f}, inliers {inl.sum()}/{len(Pg)}")
    Pin = Pg[inl]

    # plane basis
    a0 = np.array([1, 0, 0.]) if abs(n[0]) < 0.9 else np.array([0, 1, 0.])
    uax = np.cross(n, a0); uax /= np.linalg.norm(uax)
    vax = np.cross(n, uax)
    c0 = Pin.mean(0)
    uu = (Pin - c0) @ uax; vv = (Pin - c0) @ vax
    umin, umax, vmin, vmax = uu.min(), uu.max(), vv.min(), vv.max()
    # extend the observed rectangle
    uc, vc = (umin+umax)/2, (vmin+vmax)/2; uh = (umax-umin)/2*args.extend; vh = (vmax-vmin)/2*args.extend
    G = 120
    us = np.linspace(uc-uh, uc+uh, G); vs = np.linspace(vc-vh, vc+vh, G)
    grid = (c0[None, :] + np.outer(np.repeat(us, G), uax) + np.outer(np.tile(vs, G), vax))
    # colour grid from nearest real ground point
    kt = cKDTree(Pin)
    _, nn = kt.query(grid, k=1)
    gcol = Cg[inl][nn]
    faces = []
    for i in range(G-1):
        for j in range(G-1):
            a = i*G+j; faces += [(a, a+1, a+G), (a+1, a+G+1, a+G)]
    write_ply(f"{args.out}/extended_ground.ply", grid, gcol, np.array(faces))
    print(f"  extended ground: {G}x{G} grid, {len(faces)} faces → {args.out}/extended_ground.ply")
    print(f"  observed extent {umax-umin:.1f}x{vmax-vmin:.1f}m → extended {2*uh:.1f}x{2*vh:.1f}m")


if __name__ == "__main__":
    main()
