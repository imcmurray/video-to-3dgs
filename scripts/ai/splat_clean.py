#!/usr/bin/env python3
"""
splat_clean.py — use the reconstructed scene extent to crop the floater cloud out of a
trained 3DGS splat. 3DGS scatters stray low-opacity Gaussians far outside the real scene
(splat_30000's bbox was ±130 m); keeping only Gaussians within the dense-reconstruction
extent (+ margin) removes that junk, so the splat looks clean when you look around.

  python3 scripts/ai/splat_clean.py --splat splat/splat_30000.ply \
      --dense colmap_hi/dense/fused.ply --out splat/splat_clean.ply --margin 0.6
"""
import argparse
import numpy as np


def read_dense_bbox(path):
    with open(path,"rb") as f:
        f.readline(); f.readline(); props=[]; n=0
        while True:
            ln=f.readline().strip()
            if ln.startswith(b"element vertex"): n=int(ln.split()[2])
            elif ln.startswith(b"property"):
                t,nm=ln.split()[1],ln.split()[2].decode(); props.append((nm,{b"float":"<f4",b"uchar":"u1",b"double":"<f8"}[t]))
            elif ln==b"end_header": break
        dt=np.dtype([(a,b) for a,b in props]); d=np.frombuffer(f.read(dt.itemsize*n),dt,n)
    P=np.stack([d["x"],d["y"],d["z"]],1).astype(np.float64)
    return P.min(0), P.max(0)


def splat_header(f):
    assert f.readline().strip()==b"ply"; f.readline(); props=[]; n=0
    while True:
        ln=f.readline()
        if ln.startswith(b"element vertex"): n=int(ln.split()[2])
        elif ln.startswith(b"property"): props.append(ln.split()[2].decode())
        elif ln.strip()==b"end_header": break
    return n, props


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--splat", default="splat/splat_30000.ply")
    ap.add_argument("--dense", default="colmap_hi/dense/fused.ply")
    ap.add_argument("--out", default="splat/splat_clean.ply")
    ap.add_argument("--margin", type=float, default=0.6, help="expand scene bbox by this fraction")
    a=ap.parse_args()

    lo,hi = read_dense_bbox(a.dense)
    c=(lo+hi)/2; half=(hi-lo)/2*(1+a.margin)
    lo2,hi2 = c-half, c+half
    print(f"  scene bbox (dense): {lo.round(1)} .. {hi.round(1)}")
    print(f"  keep region (+{int(a.margin*100)}% margin): {lo2.round(1)} .. {hi2.round(1)}")

    f=open(a.splat,"rb"); n,props=splat_header(f); stride=len(props)*4
    data=np.frombuffer(f.read(n*stride), "<f4").reshape(n,len(props))
    xyz=data[:,0:3]
    keep=np.all((xyz>=lo2)&(xyz<=hi2),axis=1)
    kept=data[keep]
    print(f"  gaussians: {n} -> {keep.sum()} ({100*keep.sum()/n:.1f}% kept, {n-keep.sum()} floaters removed)")

    with open(a.out,"wb") as o:
        o.write(b"ply\nformat binary_little_endian 1.0\n")
        o.write(f"element vertex {keep.sum()}\n".encode())
        for p in props: o.write(f"property float {p}\n".encode())
        o.write(b"end_header\n"); o.write(kept.astype("<f4").tobytes())
    print(f"  → {a.out}")


if __name__=="__main__":
    main()
