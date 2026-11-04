"""Print objects, mesh stats and materials of one or more .glb files.

    blender --background --python scripts/blender/inspect_glb.py -- a.glb b.glb
"""
import sys

import bpy


def report(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    print(f"\n===== {path} =====")
    objs = list(bpy.data.objects)
    print(f"Objects: {len(objs)}")
    for o in objs:
        print(f"  - {o.name}  type={o.type}")
        if o.type == "MESH":
            me, d = o.data, o.dimensions
            print(f"      verts={len(me.vertices)} polys={len(me.polygons)}")
            print(f"      dims(x,y,z)=({d.x:.4f},{d.y:.4f},{d.z:.4f})")
            print(f"      location=({o.location.x:.3f},{o.location.y:.3f},{o.location.z:.3f})")
            print(f"      materials={[m.name for m in me.materials if m]}")
    print(f"Images: {[i.name for i in bpy.data.images if i.name != 'Render Result']}")


paths = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
if not paths:
    raise SystemExit("usage: blender --background --python inspect_glb.py -- file1.glb [file2.glb ...]")
for p in paths:
    report(p)
