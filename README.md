# Neural Depth Analysis: 2D to 3D Relief Pipeline

Turn a single 2D image into a **3D bas-relief** you can manufacture: a carved front, a flat back,
and a watertight STL at an exact size in millimetres, ready for CNC or 3D printing.

The pipeline uses **AI monocular depth estimation** ([Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2))
for the macro form. It fuses that with a **two-scale high-pass of the photo** for the fine carving detail,
then uses **Blender** to displace a dense mesh, close it into a solid slab, render it and export it.

| Input | Depth map | Heightmap | Render |
|---|---|---|---|
| ![](examples/cow-under-tree/input/reference.png) | ![](examples/cow-under-tree/maps/depth_preview.png) | ![](examples/cow-under-tree/maps/heightmap_preview.png) | ![](examples/cow-under-tree/renders/rake.png) |
| ![](examples/warrior-with-chakra/input/reference.png) | ![](examples/warrior-with-chakra/maps/depth_preview.png) | ![](examples/warrior-with-chakra/maps/detail_preview.png) | ![](examples/warrior-with-chakra/renders/rake.png) |

## How it works

```
photo ──▶ [1] AI depth (Depth Anything V2) ──▶ depth.png (16-bit)
photo ──▶ [2] two-scale high-pass detail ─┐
                                          ├─▶ [3] fuse + border + smooth ──▶ heightmap.png (16-bit)
depth ────────────────────────────────────┘
heightmap ──▶ [4] dense grid + Displace (Blender) ──▶ front relief
          ──▶ [5] extrude perimeter + cap ──▶ flat back, watertight solid
          ──▶ [6-8] photo material, lights, cameras, render PNGs
          ──▶ [9] export STL in mm + verify
```

**Why it's accurate:** brightness is not height. A dark groove can be physically high. So the
**AI depth model** gives the real macro shape, and the photo contributes only the fine detail:

```
height = depth + 0.45 · detail
```

The full method, with the reasoning behind each step, is in **[docs/RELIEF_PLAYBOOK.md](docs/RELIEF_PLAYBOOK.md)**.

## Project structure

```
├── scripts/                 # main pipeline (command-line tools)
│   ├── gen_depth.py         #   [1] depth estimation via Hugging Face transformers
│   ├── gen_depth_onnx.py    #   [1] same, using ONNX Runtime (no PyTorch needed)
│   ├── gen_maps.py          #   [2-3] detail extraction + heightmap fusion
│   ├── smooth_relief.py     #   rolling-ball smoothing for carving (imported inside Blender)
│   └── blender/             #   helpers run inside Blender
├── tools/                   # one-off image repair tools used for the chakra example
├── examples/
│   ├── cow-under-tree/      #   input/  maps/  renders/  (output/ is local only)
│   └── warrior-with-chakra/
├── experiments/             # early luminance-only attempts (superseded)
├── docs/RELIEF_PLAYBOOK.md  # the full 9-phase method
└── models/                  # ONNX weights go here (not committed)
```

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 1. AI depth map
python scripts/gen_depth.py path/to/photo.png -o my_relief/maps

# 2-3. fuse depth + detail into the final heightmap
python scripts/gen_maps.py path/to/photo.png my_relief/maps/depth.png -o my_relief/maps
```

Useful `gen_maps.py` options: `--detail-weight` (crispness, default 0.45), `--border 0` (no frame),
`--blur` (smoothing), `--gold-mask`.

**Phases 4–9 (the 3D part)** run inside Blender 4.2+ or 5.x. Follow
[docs/RELIEF_PLAYBOOK.md](docs/RELIEF_PLAYBOOK.md#phase-4--blender-dense-panel--displacement-the-front-3d).
Set the panel size, relief depth and backing thickness there. The defaults are 300 × 283 mm,
about 50 mm of relief and an 18 mm back.

## Examples

| Example | Panel | Notes |
|---|---|---|
| `cow-under-tree` | 300 × 283 mm | Standard pipeline |
| `warrior-with-chakra` | 300 × 283 mm | Adds a gold mask, a 15 mm low-relief variant and rolling-ball smoothing (`renders/smooth_compare/`) |

The finished STL and `.blend` files are 100–300 MB each, so they aren't in the repo.
Download them from the [Releases](../../releases) page.

## Tech stack

Python · PyTorch · Hugging Face Transformers · ONNX Runtime · OpenCV · NumPy · Blender (bpy)

## License

[MIT](LICENSE). Depth Anything V2 Small is licensed separately under Apache-2.0.
