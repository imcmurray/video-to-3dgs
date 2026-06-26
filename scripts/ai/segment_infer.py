#!/usr/bin/env python3
"""
segment_infer.py — semantic scene parsing via SegFormer-B0 / ADE20K (ONNX, GPU).
The second "AI understanding" layer: names every surface (wall, road, sky, building,
plant, pole, box, ...) so downstream we know WHAT to extend and HOW (a 'road' extends
along the ground plane; a 'wall' extends vertically; the 'sky' becomes a backdrop).

  python3 scripts/ai/segment_infer.py --image images_hi/frame_000089.jpg \
      --model ai/models/segformer_ade20k.onnx --out ai/seg
"""
import sys, os, argparse
import numpy as np
from PIL import Image
import onnxruntime as ort

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)

# ADE20K 150 classes (index = class id)
ADE20K = ("wall building sky floor tree ceiling road bed windowpane grass cabinet "
    "sidewalk person earth door table mountain plant curtain chair car water painting "
    "sofa shelf house sea mirror rug field armchair seat fence desk rock wardrobe lamp "
    "bathtub railing cushion base box column signboard chest counter sand sink skyscraper "
    "fireplace refrigerator grandstand path stairs runway case pooltable pillow screendoor "
    "stairway river bridge bookcase blind coffeetable toilet flower book hill bench "
    "countertop stove palm kitchenisland computer swivelchair boat bar arcademachine hovel "
    "bus towel light truck tower chandelier awning streetlight booth television airplane "
    "dirttrack apparel pole land bannister escalator ottoman bottle buffet poster stage van "
    "ship fountain conveyer canopy washer plaything swimmingpool stool barrel basket "
    "waterfall tent bag minibike cradle oven ball food step tank tradename microwave pot "
    "animal bicycle lake dishwasher screen blanket sculpture hood sconce vase trafficlight "
    "tray ashcan fan pier crtscreen plate monitor bulletinboard shower radiator glass clock "
    "flag").split()


def palette(n=150):
    rng = np.random.default_rng(7)
    p = rng.integers(40, 230, (n, 3), dtype=np.uint8)
    # pin a few key surfaces to intuitive colors
    fixed = {0:(120,120,120), 1:(180,120,90), 2:(120,180,255), 3:(150,150,150),
             6:(80,80,80), 11:(160,160,140), 4:(40,160,40), 17:(40,180,40),
             9:(120,200,90), 32:(200,160,80), 41:(230,60,60), 42:(230,120,60),
             87:(255,220,0), 93:(255,120,200), 13:(140,110,80)}
    for k,v in fixed.items(): p[k]=v
    return p


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--model", default="ai/models/segformer_ade20k.onnx")
    ap.add_argument("--out", default="ai/seg")
    return ap.parse_args()


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.image))[0]

    sess = ort.InferenceSession(a.model, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    print(f"  provider: {sess.get_providers()[0]} | in '{inp.name}'{inp.shape} out '{out.name}'{out.shape}")

    img = Image.open(a.image).convert("RGB"); W0, H0 = img.size
    rs = img.resize((512, 512), Image.BILINEAR)
    x = (np.asarray(rs, np.float32)/255.0 - IMAGENET_MEAN)/IMAGENET_STD
    x = np.transpose(x, (2,0,1))[None].astype(np.float32)

    logits = sess.run([out.name], {inp.name: x})[0]      # [1,150,h,w]
    cls = np.argmax(logits[0], 0).astype(np.uint8)        # [h,w]
    cls_img = Image.fromarray(cls).resize((W0, H0), Image.NEAREST)
    cls = np.asarray(cls_img)

    pal = palette()
    color = pal[cls]
    Image.fromarray(cls).save(f"{a.out}/{name}_classes.png")            # raw class ids
    Image.fromarray(color).save(f"{a.out}/{name}_seg.png")             # colorized
    overlay = (0.45*np.asarray(img, np.float32) + 0.55*color).astype(np.uint8)
    Image.fromarray(overlay).save(f"{a.out}/{name}_overlay.png")

    ids, counts = np.unique(cls, return_counts=True)
    order = np.argsort(-counts)
    print("  surfaces found (% of image):")
    for i in order[:10]:
        c = ids[i]; pct = 100*counts[i]/cls.size
        nm = ADE20K[c] if c < len(ADE20K) else f"class{c}"
        print(f"    {pct:5.1f}%  {nm}")


if __name__ == "__main__":
    main()
