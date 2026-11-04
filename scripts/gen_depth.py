"""Phase 2 - AI monocular depth estimation (Depth Anything V2 via Hugging Face).

Writes a 16-bit depth map (near = white = raised relief) upscaled to a fixed
long edge, plus an 8-bit preview.

    python scripts/gen_depth.py examples/cow-under-tree/input/reference.png \
        -o examples/cow-under-tree/maps
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

DEFAULT_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def estimate_depth(image_path: Path, model_id: str, long_edge: int) -> np.ndarray:
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    print("loaded", image_path, (W, H))

    proc = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model.eval()

    inputs = proc(images=img, return_tensors="pt")
    with torch.no_grad():
        pred = model(**inputs).predicted_depth  # [1,h,w], larger = closer

    pred = torch.nn.functional.interpolate(
        pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
    ).squeeze().cpu().numpy().astype(np.float32)

    # normalize: near (large) -> high/white = raised relief
    d = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    scale = long_edge / max(W, H)
    nW, nH = int(round(W * scale)), int(round(H * scale))
    return np.clip(cv2.resize(d, (nW, nH), interpolation=cv2.INTER_CUBIC), 0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, help="input photo")
    ap.add_argument("-o", "--out-dir", type=Path, default=None, help="output folder (default: next to image)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    ap.add_argument("--long-edge", type=int, default=2048, help="output long-edge resolution in px")
    args = ap.parse_args()

    out_dir = args.out_dir or args.image.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    d = estimate_depth(args.image, args.model, args.long_edge)
    cv2.imwrite(str(out_dir / "depth.png"), (d * 65535).astype(np.uint16))
    cv2.imwrite(str(out_dir / "depth_preview.png"), (d * 255).astype(np.uint8))
    print("saved", out_dir / "depth.png", d.shape[::-1])


if __name__ == "__main__":
    main()
