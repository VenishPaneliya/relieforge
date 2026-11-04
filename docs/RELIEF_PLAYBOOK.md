# Bas-Relief from a Single Photo — Pipeline Guide

> Paths below are relative to an example folder laid out as `input/`, `maps/`, `renders/`, `output/`
> (see `examples/`). The code blocks in phases 2–3 show the core logic; the runnable versions
> are `scripts/gen_depth.py` and `scripts/gen_maps.py`.

> **What this makes:** Input is **one 2D photo**. Output is a **physical 3D object** whose
> **front face is a carved 3D relief** of the photo and whose **back face is flat (a plain 2D slab)** —
> i.e. a one-sided relief on a solid backing. Output = **render images (PNG)** + a **watertight STL**
> for CNC / 3D printing, built to an exact physical size in millimetres.
>
> This is the pipeline that produced the Sudarshan-Chakra relief in `examples/warrior-with-chakra`.
> Follow the same phases with any new photo to reproduce the result.

---

## 0. Inputs

| Input | Example | Notes |
|-------|---------|-------|
| **1 clean photo** | `input/reference.png` | Highest resolution you have. **No watermark.** A flat, front-on view of the artwork works best. |
| **Panel size (X × Y)** | 300 × 283 mm | The physical width/height of the finished plaque. |
| **Relief depth (Z carve)** | 35–70 mm (we used ~48 mm) | How far the carving rises. This is the *front* 3D part. |
| **Backing thickness** | +18 mm | Flat solid behind the lowest carved point → gives the flat 2D back. |
| **Output wanted** | Render + STL (or just one) | Render = picture; STL = manufacturable file. |

The numbers above are the defaults used throughout this guide.

---

## Why this pipeline is accurate (the 6 root-cause fixes)

These are *why* it works — keep them, don't regress to the old way:

1. **Estimate depth, don't guess it from brightness.** Brightness ≠ height (a dark groove can be
   physically high). We use an **AI monocular depth model (Depth Anything V2)** to get the real macro
   form. ~80% of the accuracy comes from this one change.
2. **Clean, high-res source image.** Watermarks and low resolution get *baked into* the heightmap.
   Garbage in → garbage out.
3. **Separate macro shape from micro detail, then fuse them.** AI depth = big shape (who's in front);
   a **two-scale high-pass of the photo** = fine carving (filigree, grooves, folds).
   `height = depth + 0.45·detail`. Pure depth is mushy; pure detail is flat. The fusion is the trick.
4. **Don't fight unwinnable color separation.** Trying to mask "gold vs wood" by colour was
   mathematically impossible (near-identical in LAB/HSV). We use the **photo itself as the surface
   colour (albedo)** and the problem disappears.
5. **Enough mesh density to hold the detail.** A heightmap is only as sharp as the geometry under it.
   ~1.3–1.9 M vertices lets the displacement resolve fine filigree. Coarse meshes throw detail away.
6. **Pin it to a physical spec and verify numerically.** mm units, fixed Z-range, flat back,
   watertight check (0 non-manifold edges). Turns "looks-ish right" into a verified manufacturable part.

---

## Pipeline overview (9 phases)

```
photo ──▶ [1] AI depth ──▶ depth.png (16-bit)
photo ──▶ [2] detail high-pass ─┐
                                ├─▶ [3] fuse + border + smooth ──▶ heightmap.png (16-bit)
depth ──────────────────────────┘
heightmap ──▶ [4] dense grid + Displace ──▶ 3D front relief (verify Z-range)
           ──▶ [5] extrude perimeter down + cap ──▶ FLAT BACK, watertight slab
photo     ──▶ [6] material (photo as albedo)
           ──▶ [7] lights + 2 cameras
           ──▶ [8] render PNGs (off-screen)
slab      ──▶ [9] export STL (mm scale) + verify watertight
```

---

## Phase 1 — Python environment (one-time setup)

A venv next to the project with CPU PyTorch + Depth Anything + OpenCV.

```powershell
# from project root
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Python path used everywhere below: `.\.venv\Scripts\python.exe`

---

## Phase 2 — AI depth map  (`scripts/gen_depth.py`)

Runs Depth Anything V2 (Small) on the photo → 16-bit depth, near = white = raised, upscaled to 2048 px.

```python
import torch, numpy as np, cv2
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

REF   = r"...\input\reference.png"
OUT16 = r"...\maps\depth.png"              # 16-bit working depth
OUT8  = r"...\maps\depth_preview.png"      # 8-bit preview
MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
LONG_EDGE = 2048

img = Image.open(REF).convert("RGB"); W, H = img.size
proc  = AutoImageProcessor.from_pretrained(MODEL)
model = AutoModelForDepthEstimation.from_pretrained(MODEL); model.eval()

inputs = proc(images=img, return_tensors="pt")
with torch.no_grad():
    pred = model(**inputs).predicted_depth          # larger = closer
pred = torch.nn.functional.interpolate(
    pred.unsqueeze(1), size=(H, W), mode="bicubic", align_corners=False
).squeeze().cpu().numpy().astype(np.float32)

d = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)   # near -> high/white
scale = LONG_EDGE / max(W, H)
nW, nH = int(round(W*scale)), int(round(H*scale))
d_up = np.clip(cv2.resize(d, (nW, nH), interpolation=cv2.INTER_CUBIC), 0, 1)

cv2.imwrite(OUT16, (d_up*65535).astype(np.uint16))
cv2.imwrite(OUT8,  (d_up*255).astype(np.uint8))
```

Run: `.\.venv\Scripts\python.exe scripts\gen_depth.py <example>\input\reference.png -o <example>\maps`
**Check:** main subject should be brightest (highest); background recedes (darker).

---

## Phase 3 — Heightmap fusion  (`scripts/gen_maps.py`)

Macro depth + micro detail → final 16-bit heightmap, with a flat raised border frame and CNC smoothing.

```python
import numpy as np, cv2
REF   = r"...\input\reference.png"
DEPTH = r"...\maps\depth.png"
OUT   = r"...\maps"

depth = cv2.imread(DEPTH, cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535.0
H, W = depth.shape
bgr  = cv2.resize(cv2.imread(REF, cv2.IMREAD_COLOR), (W, H), interpolation=cv2.INTER_CUBIC)
lum  = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

def highpass(img, sigma):                       # carved detail extractor
    return img - cv2.GaussianBlur(img, (0,0), sigma)
hp_coarse = highpass(lum, 18.0)                 # broad grooves / flame ridges
hp_fine   = highpass(lum, 5.0)                  # fine filigree
detail = 0.6*hp_coarse + 0.4*hp_fine
m = np.percentile(np.abs(detail), 99) + 1e-6
detail = np.clip(detail / (2*m), -0.5, 0.5)     # normalize to ~[-0.5,0.5]

height = depth + 0.45*detail                    # <<< THE FUSION (tune 0.45)
height = (height - height.min()) / (height.max() - height.min() + 1e-8)

# flat raised border frame (outer ~2.5%)
b = int(round(0.025*max(W, H)))
frame = np.zeros((H, W), np.float32)
frame[:b,:]=1; frame[-b:,:]=1; frame[:,:b]=1; frame[:,-b:]=1
height = np.where(frame > 0, 0.55, height)      # border sits at level 0.55

height = np.clip(cv2.GaussianBlur(height, (0,0), 0.8), 0, 1)   # kill 1-px spikes
cv2.imwrite(OUT + r"\heightmap.png", (height*65535).astype(np.uint16))
cv2.imwrite(OUT + r"\heightmap_preview.png", (height*255).astype(np.uint8))
```

Run: `.\.venv\Scripts\python.exe scripts\gen_maps.py <example>\input\reference.png <example>\maps\depth.png -o <example>\maps`
(options: `--detail-weight`, `--border`, `--border-level`, `--blur`, `--gold-mask`)
**Check the preview:** subject raised, detail crisp, border a clean flat frame.

> Note: this version skips a colour "gold mask" — it proved unsolvable by colour. We colour the
> render with the photo itself (Phase 6). Only revisit a mask if a future image has genuinely
> separable colours.

---

## Phase 4 — Blender: dense panel + displacement (the FRONT 3D)

Run inside Blender (Scripting tab, or `blender --python <script>.py`). Builds a fresh mm-unit scene and a dense grid,
then displaces it with the heightmap.

```python
import bpy, numpy as np
bpy.ops.wm.read_homefile(use_empty=True)
sc = bpy.context.scene
sc.unit_settings.system='METRIC'; sc.unit_settings.length_unit='MILLIMETERS'; sc.unit_settings.scale_length=1.0

# dense grid (~1.36M verts). Bump subdivisions for finer detail, lower if RAM-limited.
bpy.ops.mesh.primitive_grid_add(x_subdivisions=1200, y_subdivisions=1132, size=1.0)
panel = next(o for o in bpy.data.objects if o.type=='MESH'); panel.name="ChakraPanel"
panel.dimensions = (0.300, 0.283, 0.0)          # <<< PANEL SIZE in metres
bpy.context.view_layer.objects.active = panel; panel.select_set(True)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

img = bpy.data.images.load(r"...\maps\heightmap.png", check_existing=True)
img.colorspace_settings.name='Non-Color'
tex = bpy.data.textures.new("ChakraHeight", type='IMAGE'); tex.image=img; tex.extension='EXTEND'
md = panel.modifiers.new("Displace", type='DISPLACE')
md.texture=tex; md.texture_coords='UV'; md.mid_level=0.0
md.strength = 0.050                              # <<< RELIEF DEPTH in metres (0.050 = 50mm)
```

**Verify the Z carve is inside your spec (35–70 mm):**
```python
deps = bpy.context.evaluated_depsgraph_get(); ev = panel.evaluated_get(deps); me = ev.to_mesh()
n=len(me.vertices); co=np.empty(n*3,np.float32); me.vertices.foreach_get("co",co); z=co[2::3]
print("relief Z-range mm:", round((z.max()-z.min())*1000,2)); ev.to_mesh_clear()
```
Adjust `md.strength` until the printed range lands where you want, then **apply** the modifier:
```python
bpy.ops.object.modifier_apply(modifier="Displace")
```
**Save the .blend now** (and after every big step) so a crash costs nothing.

---

## Phase 5 — Flat back (the BACK 2D) → watertight slab

The displaced grid is an open surface. The border is flat, so we extrude the whole perimeter
straight **down** to one Z and cap it → solid block with a **flat 2D back**.

```python
import bpy, bmesh
panel = bpy.data.objects["ChakraPanel"]; me = panel.data
BOTTOM_Z = -0.018                                # <<< flat back at -18mm

bm = bmesh.new(); bm.from_mesh(me)
boundary = [e for e in bm.edges if e.is_boundary]
ret = bmesh.ops.extrude_edge_only(bm, edges=boundary)
for v in [g for g in ret['geom'] if isinstance(g, bmesh.types.BMVert)]:
    v.co.z = BOTTOM_Z                            # flatten extruded ring to one plane
bottom_edges = [e for e in bm.edges if e.is_boundary]
bmesh.ops.triangle_fill(bm, use_beauty=True, use_dissolve=False, edges=bottom_edges)  # cap
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
bm.to_mesh(me); bm.free(); me.update()
```

**Verify watertight (must be 0 / 0):**
```python
import bmesh
bm = bmesh.new(); bm.from_mesh(bpy.data.objects["ChakraPanel"].data)
print("boundary:", sum(1 for e in bm.edges if e.is_boundary),
      "non-manifold:", sum(1 for e in bm.edges if not e.is_manifold)); bm.free()
```

---

## Phase 6 — Material (photo as albedo)

Principled BSDF with the **original photo** as Base Color (sidesteps colour-masking entirely).

```python
import bpy
mat = bpy.data.materials.new("ChakraWood"); mat.use_nodes=True
nt = mat.node_tree; nt.nodes.clear()
out  = nt.nodes.new("ShaderNodeOutputMaterial");  out.location=(600,0)
bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled");   bsdf.location=(300,0)
tex  = nt.nodes.new("ShaderNodeTexImage");         tex.location=(0,0)
im = bpy.data.images.load(r"...\input\reference.png", check_existing=True)
im.colorspace_settings.name='sRGB'; tex.image=im
nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
bsdf.inputs['Roughness'].default_value = 0.45
p = bpy.data.objects["ChakraPanel"]; p.data.materials.clear(); p.data.materials.append(mat)
```

---

## Phase 7 — Lights + two cameras

Upper-left **raking** key light (makes carving cast shadows = reads as 3D), soft fill, grazing rim.
Camera A straight-on, Camera B 3/4 raking. All TRACK_TO a target above the centre.

```python
import bpy
sc=bpy.context.scene
def track(o,t):
    c=o.constraints.new('TRACK_TO'); c.target=t; c.track_axis='TRACK_NEGATIVE_Z'; c.up_axis='UP_Y'
tgt=bpy.data.objects.new("RelTarget",None); sc.collection.objects.link(tgt); tgt.location=(0,0,0.025)
def area(n,loc,e,s):
    l=bpy.data.lights.new(n,'AREA'); l.energy=e; l.size=s
    o=bpy.data.objects.new(n,l); sc.collection.objects.link(o); o.location=loc; track(o,tgt); return o
area("KeyLight",(-0.30,0.30,0.32),22,0.30)      # upper-left raking
area("FillLight",(0.30,-0.18,0.42),6,0.45)      # soft fill
area("RimLight",(0.0,0.34,0.18),8,0.25)         # grazing rim
sc.world.use_nodes=True
bg=sc.world.node_tree.nodes.get("Background"); bg.inputs[1].default_value=0.30   # ambient
def cam(n,loc,lens):
    c=bpy.data.cameras.new(n); c.lens=lens
    o=bpy.data.objects.new(n,c); sc.collection.objects.link(o); o.location=loc; track(o,tgt); return o
camA=cam("CamA_Front",(0.0,0.0,0.58),60)        # straight-on
camB=cam("CamB_Rake",(0.16,-0.20,0.46),65)      # 3/4 raking
sc.camera=camA
```

---

## Phase 8 — Render (off-screen to PNG — never live "Rendered" viewport)

> Lesson learned: switching a 1M+ vert mesh to live Rendered viewport **crashes Blender (OOM)**.
> Always render straight to a file with `bpy.ops.render.render(write_still=True)`.

```python
import bpy, os
sc=bpy.context.scene; outdir=r"...\renders"; os.makedirs(outdir,exist_ok=True)
try: sc.render.engine='BLENDER_EEVEE_NEXT'
except: sc.render.engine='BLENDER_EEVEE'
sc.render.resolution_x=1600; sc.render.resolution_y=1509
if hasattr(sc.eevee,'use_gtao'): sc.eevee.use_gtao=True
if hasattr(sc.eevee,'taa_render_samples'): sc.eevee.taa_render_samples=64
for name in ("CamA_Front","CamB_Rake"):
    sc.camera=bpy.data.objects[name]
    sc.render.filepath=os.path.join(outdir, f"render_{name}.png")
    bpy.ops.render.render(write_still=True)
```

---

## Phase 9 — Export STL (mm scale) + final verify

```python
import bpy, os
stl=r"...\output\relief.stl"
p=bpy.data.objects["ChakraPanel"]; bpy.ops.object.select_all(action='DESELECT'); p.select_set(True)
bpy.context.view_layer.objects.active=p
try:
    bpy.ops.wm.stl_export(filepath=stl, export_selected_objects=True,
                          global_scale=1000.0, ascii_format=False, apply_modifiers=True)
except Exception:
    bpy.ops.export_mesh.stl(filepath=stl, use_selection=True, global_scale=1000.0, ascii=False)
bpy.ops.wm.save_as_mainfile(filepath=r"...\output\relief.blend")
```
`global_scale=1000` converts metres→millimetres so slicers read true size.

**Verify the STL's real bounding box (outside Blender):**
```python
import struct, numpy as np
with open(r"...\output\relief.stl",'rb') as f:
    f.read(80); n=struct.unpack('<I',f.read(4))[0]
    d=np.frombuffer(f.read(n*50),np.uint8).reshape(n,50)[:, :48].view('<f4').reshape(n,12)
    v=d[:,3:12].reshape(-1,3); s=v.max(0)-v.min(0)
    print("tris:",n,"size mm X%.2f Y%.2f Z%.2f"%(s[0],s[1],s[2]))
```
Expect e.g. `300 × 283 × 67 mm` and Z carve within your 35–70 mm spec.

---

## Tunable parameters (what to change for a different look)

| Want… | Change | In |
|-------|--------|-----|
| Deeper / shallower carving | `md.strength` (e.g. 0.035–0.070) | Phase 4 |
| Crisper fine detail | detail weight `0.45` ↑ (e.g. 0.6) | Phase 3 |
| Smoother (less wood-grain noise) | detail weight ↓ + final blur sigma ↑ | Phase 3 |
| Bigger / smaller plaque | `panel.dimensions` | Phase 4 |
| Thicker back | `BOTTOM_Z` more negative | Phase 5 |
| Finer mesh (more RAM) | grid `x/y_subdivisions` ↑ | Phase 4 |
| No raised border | delete the `frame` block | Phase 3 |
| Harder shadows in render | KeyLight `size` ↓, `energy` ↑ | Phase 7 |

---

## Checklist for a new image

1. Clean / verify the photo (high-res, no watermark) → `input/reference.png`
2. AI depth → `scripts/gen_depth.py`
3. Fuse heightmap → `scripts/gen_maps.py`
4. Dense grid + displace in Blender (verify Z-range)
5. Flat-back solidify (verify watertight: 0 boundary / 0 non-manifold)
6. Photo material → 7. lights + 2 cameras → 8. render PNGs
9. Export mm STL (verify bounding box) and save the `.blend`
