# Model weights

Model weights are not committed. They're too large for git.

- **`scripts/gen_depth.py`** downloads `depth-anything/Depth-Anything-V2-Small-hf` from
  Hugging Face automatically the first time it runs. You don't need to do anything.
- **`scripts/gen_depth_onnx.py`** (the ONNX backend) needs `depth_anything_v2_small.onnx` (~95 MB)
  in this folder. You can get an ONNX export of Depth Anything V2 Small from the
  [Depth-Anything-V2 project](https://github.com/DepthAnything/Depth-Anything-V2) or a community ONNX export,
  or pass another path with `--model`.

Depth Anything V2 Small is released under the Apache-2.0 license.
