#!/usr/bin/env python3
"""
check_depth_alignment.py — feasibility gate for local scene completion.

Monocular depth (Depth-Anything) is only affine-invariant. To extend real surfaces
we must place it in COLMAP's metric frame. COLMAP already knows the true depth of the
sparse feature points it triangulated in each image. So: at those known pixels, fit
   1/Z_colmap  ≈  a * mono + b      (mono is disparity-like: near = large)
and report R². High R² ⇒ a per-frame scale+shift snaps mono depth onto the real
geometry ⇒ the whole plane-fit-and-extend approach is viable, locally.

  python3 scripts/ai/check_depth_alignment.py --frame frame_000089.jpg \
      --sparse colmap_hi/sparse/0 --depth16 ai/depth/frame_000089_depth16.png
"""
import sys, os, argparse
import numpy as np
from PIL import Image


def quat2mat(qw, qx, qy, qz):
    n = np.sqrt(qw*qw+qx*qx+qy*qy+qz*qz); qw,qx,qy,qz = qw/n,qx/n,qy/n,qz/n
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),   2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),   1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw),   1-2*(qx*qx+qy*qy)]], np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True)
    ap.add_argument("--sparse", default="colmap_hi/sparse/0")
    ap.add_argument("--depth16", required=True)
    a = ap.parse_args()

    # --- find the image's pose + its 2D->3D observations in images.txt ---
    qvec = tvec = None; obs = []
    with open(os.path.join(a.sparse, "images.txt")) as f:
        lines = [l for l in f if not l.startswith("#") and l.strip()]
    for i in range(0, len(lines), 2):
        e = lines[i].split()
        if e[9] == a.frame:
            qvec = tuple(map(float, e[1:5])); tvec = np.array(list(map(float, e[5:8])))
            pts = lines[i+1].split()
            for j in range(0, len(pts), 3):
                pid = int(pts[j+2])
                if pid != -1:
                    obs.append((float(pts[j]), float(pts[j+1]), pid))
            break
    if qvec is None:
        print(f"ERROR: {a.frame} not found in model"); sys.exit(1)

    # --- 3D coords for the observed points ---
    p3d = {}
    with open(os.path.join(a.sparse, "points3D.txt")) as f:
        for l in f:
            if l.startswith("#") or not l.strip(): continue
            e = l.split(); p3d[int(e[0])] = np.array(list(map(float, e[1:4])))

    R = quat2mat(*qvec)
    depth = np.asarray(Image.open(a.depth16), np.float32) / 65535.0   # normalized mono (affine ok)
    H, W = depth.shape

    Zc, mono = [], []
    for (x, y, pid) in obs:
        if pid not in p3d: continue
        z = (R @ p3d[pid] + tvec)[2]            # true metric depth (camera z)
        xi, yi = int(round(x)), int(round(y))
        if z > 1e-3 and 0 <= xi < W and 0 <= yi < H:
            Zc.append(z); mono.append(depth[yi, xi])
    Zc = np.array(Zc); mono = np.array(mono)
    print(f"  {a.frame}: {len(Zc)} valid sparse points to fit against")

    disp = 1.0 / Zc                              # COLMAP disparity
    # robust least-squares fit disp ≈ a*mono + b
    A = np.vstack([mono, np.ones_like(mono)]).T
    (a_, b_), *_ = np.linalg.lstsq(A, disp, rcond=None)
    pred = A @ np.array([a_, b_])
    ss_res = float(np.sum((disp - pred)**2)); ss_tot = float(np.sum((disp - disp.mean())**2))
    r2 = 1 - ss_res/(ss_tot + 1e-12)
    # back-projected depth error
    Zpred = 1.0 / np.clip(pred, 1e-6, None)
    rel_err = np.median(np.abs(Zpred - Zc) / Zc) * 100
    print(f"  fit: 1/Z ≈ {a_:.4f}*mono + {b_:.4f}")
    print(f"  R² = {r2:.4f}   (｜ >0.9 = excellent, mono snaps onto COLMAP geometry)")
    print(f"  median depth error after alignment: {rel_err:.1f}%")


if __name__ == "__main__":
    main()
