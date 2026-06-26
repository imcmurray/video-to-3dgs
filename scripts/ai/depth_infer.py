#!/usr/bin/env python3
"""
depth_infer.py — monocular depth via Depth-Anything V2 (ONNX, GPU through onnxruntime).
The first "AI understanding" layer: per-pixel geometry for each frame, used downstream
to fit + extend planar surfaces (walls, road, ground) and complete the scene.

  python3 scripts/ai/depth_infer.py --image images_hi/frame_000089.jpg \
      --model ai/models/depth_anything_v2_vits.onnx --out ai/depth

Outputs: <name>_depth16.png (16-bit raw, for fusion) and <name>_depth_vis.png (preview).
"""
import sys, os, argparse
import numpy as np
from PIL import Image
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="ai/models/depth_anything_v2_vits.onnx")
    p.add_argument("--out", default="ai/depth")
    p.add_argument("--size", type=int, default=518, help="inference size (multiple of 14)")
    return p.parse_args()


def colorize(depth):
    """Map a normalized depth array (0..1) to an RGB preview (turbo-ish)."""
    d = np.clip(depth, 0, 1)
    # simple perceptual ramp: near=warm, far=cool
    stops = np.array([[48,18,59],[33,144,141],[143,215,68],[253,231,55],[122,4,3]], np.float32)/255
    pos = np.linspace(0, 1, len(stops))
    rgb = np.stack([np.interp(d.ravel(), pos, stops[:, c]) for c in range(3)], 1)
    return (rgb.reshape(*d.shape, 3) * 255).astype(np.uint8)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.image))[0]

    sess = ort.InferenceSession(
        a.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    out = sess.get_outputs()[0]
    print(f"  provider: {sess.get_providers()[0]}")
    print(f"  input  '{inp.name}' {inp.shape} | output '{out.name}' {out.shape}")

    img = Image.open(a.image).convert("RGB")
    W0, H0 = img.size
    s = a.size - (a.size % 14)
    rs = img.resize((s, s), Image.BILINEAR)
    x = (np.asarray(rs, np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)  # NCHW

    depth = sess.run([out.name], {inp.name: x})[0]
    depth = np.squeeze(depth)                                  # H,W
    # resize back to original frame size
    depth_img = Image.fromarray(depth).resize((W0, H0), Image.BILINEAR)
    depth = np.asarray(depth_img, np.float32)

    dmin, dmax = float(depth.min()), float(depth.max())
    norm = (depth - dmin) / (dmax - dmin + 1e-8)
    # Depth-Anything outputs inverse depth (near=large) → near is bright in preview
    Image.fromarray((norm * 65535).astype(np.uint16)).save(f"{a.out}/{name}_depth16.png")
    Image.fromarray(colorize(norm)).save(f"{a.out}/{name}_depth_vis.png")
    print(f"  depth range [{dmin:.3f},{dmax:.3f}] → {a.out}/{name}_depth_vis.png")


if __name__ == "__main__":
    main()
