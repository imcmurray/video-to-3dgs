#!/usr/bin/env python3
"""
segment_batch.py — run ADE20K semantic segmentation over many frames (model loaded
once), saving compact per-frame class-id maps (uint8 PNG) used to label the 3D cloud.

  python3 scripts/ai/segment_batch.py --images colmap_hi/dense/images \
      --model ai/models/segformer_ade20k.onnx --out ai/seg_hi --every 3
"""
import os, glob, argparse
import numpy as np
from PIL import Image
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--model", default="ai/models/segformer_ade20k.onnx")
    ap.add_argument("--out", default="ai/seg_hi")
    ap.add_argument("--every", type=int, default=3, help="process every Nth frame")
    ap.add_argument("--size", type=int, default=512, help="model input size (B0=512, B5=640)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    sess = ort.InferenceSession(args.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name

    files = sorted(glob.glob(os.path.join(args.images, "*.jpg")) +
                   glob.glob(os.path.join(args.images, "*.png")))[::args.every]
    print(f"  {len(files)} frames, provider {sess.get_providers()[0]}")
    for n, fp in enumerate(files):
        img = Image.open(fp).convert("RGB"); W, H = img.size
        x = (np.asarray(img.resize((args.size, args.size), Image.BILINEAR), np.float32)/255 - MEAN)/STD
        x = np.transpose(x, (2, 0, 1))[None].astype(np.float32)
        cls = np.argmax(sess.run([oname], {iname: x})[0][0], 0).astype(np.uint8)
        Image.fromarray(cls).resize((W, H), Image.NEAREST).save(
            os.path.join(args.out, os.path.splitext(os.path.basename(fp))[0] + "_classes.png"))
        if n % 20 == 0:
            print(f"    {n}/{len(files)}")
    print(f"  done → {args.out}")


if __name__ == "__main__":
    main()
