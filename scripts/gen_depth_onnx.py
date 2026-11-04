"""Phase 2 (alternative backend) - Depth Anything V2 via ONNX Runtime.

Same outputs as gen_depth.py but without PyTorch/transformers. Needs the ONNX
weights in models/ (not committed - see README).

    python scripts/gen_depth_onnx.py examples/warrior-with-chakra/input/reference.png \
        -o examples/warrior-with-chakra/maps
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

REPO = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = REPO / "models" / "depth_anything_v2_small.onnx"
INPUT_SIZE = 518
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", type=Path, help="input photo")
    ap.add_argument("-o", "--out-dir", type=Path, default=None, help="output folder (default: next to image)")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="path to .onnx weights")
    ap.add_argument("--long-edge", type=int, default=2048, help="output long-edge resolution in px")
    args = ap.parse_args()

    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]

    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"could not read {args.image}")
    H, W = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    r = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_CUBIC)
    t = np.transpose((r - MEAN) / STD, (2, 0, 1))[None].astype(np.float32)

    d = np.squeeze(sess.run([out.name], {inp.name: t})[0])
    d = (d - d.min()) / (d.max() - d.min() + 1e-6)  # 0..1, larger = closer = raised

    scale = args.long_edge / max(W, H)
    nW, nH = int(round(W * scale)), int(round(H * scale))
    d = np.clip(cv2.resize(d, (nW, nH), interpolation=cv2.INTER_CUBIC), 0, 1)

    out_dir = args.out_dir or args.image.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "depth.png"), (d * 65535).astype(np.uint16))
    cv2.imwrite(str(out_dir / "depth_preview.png"), (d * 255).astype(np.uint8))
    print("saved", out_dir / "depth.png", (nW, nH))


if __name__ == "__main__":
    main()
