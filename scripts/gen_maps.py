"""Phase 3 - fuse AI depth (macro form) with a two-scale photo high-pass (micro
carving detail) into the final 16-bit heightmap.

    height = depth + DETAIL_WEIGHT * detail

Adds a flat raised border frame and a light blur to remove 1-px spikes
(CNC / print friendly).

    python scripts/gen_maps.py examples/cow-under-tree/input/reference.png \
        examples/cow-under-tree/maps/depth.png -o examples/cow-under-tree/maps
"""
import argparse
from pathlib import Path

import cv2
import numpy as np


def highpass(img, sigma):
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def build_heightmap(bgr, depth, detail_weight, border_frac, border_level, blur_sigma):
    lum = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    detail = 0.6 * highpass(lum, 18.0) + 0.4 * highpass(lum, 5.0)  # broad grooves + fine filigree
    m = np.percentile(np.abs(detail), 99) + 1e-6
    detail = np.clip(detail / (2 * m), -0.5, 0.5)

    height = depth + detail_weight * detail  # <<< THE FUSION
    height = (height - height.min()) / (height.max() - height.min() + 1e-8)

    if border_frac > 0:
        H, W = height.shape
        b = int(round(border_frac * max(W, H)))
        frame = np.zeros((H, W), bool)
        frame[:b, :] = frame[-b:, :] = frame[:, :b] = frame[:, -b:] = True
        height = np.where(frame, border_level, height)

    height = np.clip(cv2.GaussianBlur(height, (0, 0), blur_sigma), 0, 1)
    return height, detail


def gold_mask(bgr):
    """Gilded regions = saturated, bright, yellow-orange. Optional, image-specific."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = hsv[..., 0], hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    gold = (((h >= 12) & (h <= 38)) & (s > 0.45) & (v > 0.45)).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, k)
    return cv2.morphologyEx(gold, cv2.MORPH_CLOSE, k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, help="input photo")
    ap.add_argument("depth", type=Path, help="16-bit depth.png from gen_depth.py")
    ap.add_argument("-o", "--out-dir", type=Path, default=None, help="output folder (default: next to depth)")
    ap.add_argument("--detail-weight", type=float, default=0.45, help="higher = crisper carving")
    ap.add_argument("--border", type=float, default=0.025, help="border frame width as fraction of long edge (0 = none)")
    ap.add_argument("--border-level", type=float, default=0.55, help="border height 0..1")
    ap.add_argument("--blur", type=float, default=0.8, help="final smoothing sigma in px")
    ap.add_argument("--gold-mask", action="store_true", help="also write an HSV gold mask")
    args = ap.parse_args()

    depth = cv2.imread(str(args.depth), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
    H, W = depth.shape
    bgr = cv2.resize(cv2.imread(str(args.image), cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_CUBIC)

    height, detail = build_heightmap(bgr, depth, args.detail_weight, args.border, args.border_level, args.blur)

    out = args.out_dir or args.depth.parent
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "heightmap.png"), (height * 65535).astype(np.uint16))
    cv2.imwrite(str(out / "heightmap_preview.png"), (height * 255).astype(np.uint8))
    cv2.imwrite(str(out / "detail_preview.png"), ((detail * 0.5 + 0.5) * 255).astype(np.uint8))
    if args.gold_mask:
        cv2.imwrite(str(out / "gold_mask.png"), gold_mask(bgr))
    print("heightmap written", (W, H), "->", out)


if __name__ == "__main__":
    main()
