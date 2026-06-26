#!/usr/bin/env python3
"""
splat_merge.py — append the completion Gaussians (extension surfaces) to the trained
3DGS splat, producing one .ply you can drop into SuperSplat. The trained splat keeps
its photoreal quality for the seen scene; the appended flat Gaussians fill the void
that otherwise breaks down when you look around.

  python3 scripts/ai/splat_merge.py --base splat/splat_30000.ply \
      --add ai/complete/completion_gaussians.ply --out splat/splat_completed.ply
"""
import argparse


def header(path):
    f = open(path, "rb")
    assert f.readline().strip() == b"ply"
    f.readline()                                   # format line
    props, n = [], 0
    while True:
        ln = f.readline()
        if ln.startswith(b"element vertex"): n = int(ln.split()[2])
        elif ln.startswith(b"property"): props.append(ln.split()[2].decode())
        elif ln.strip() == b"end_header": break
    return n, props, f                             # f positioned at data start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="splat/splat_30000.ply")
    ap.add_argument("--add", default="ai/complete/completion_gaussians.ply")
    ap.add_argument("--out", default="splat/splat_completed.ply")
    a = ap.parse_args()

    n1, p1, f1 = header(a.base)
    n2, p2, f2 = header(a.add)
    if p1 != p2:
        raise SystemExit(f"property mismatch:\n base {len(p1)}: {p1[:12]}…\n add  {len(p2)}: {p2[:12]}…")
    d1, d2 = f1.read(), f2.read()
    stride = len(p1) * 4
    assert len(d1) == n1*stride and len(d2) == n2*stride, "size mismatch"

    with open(a.out, "wb") as o:
        o.write(b"ply\nformat binary_little_endian 1.0\n")
        o.write(f"element vertex {n1+n2}\n".encode())
        for p in p1: o.write(f"property float {p}\n".encode())
        o.write(b"end_header\n"); o.write(d1); o.write(d2)
    print(f"  merged: {n1} trained + {n2} completion = {n1+n2} gaussians → {a.out}")


if __name__ == "__main__":
    main()
