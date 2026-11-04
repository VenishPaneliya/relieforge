import bpy, os

blend_dir = os.path.dirname(bpy.data.filepath)
out = os.path.join(blend_dir, "chakra_relief_export.obj")

# Gather mesh objects (work on copies so originals stay untouched)
mesh_objs = [o for o in bpy.data.objects if o.type == 'MESH']
print("MESH OBJECTS FOUND:", [o.name for o in mesh_objs])

bpy.ops.object.select_all(action='DESELECT')

copies = []
for src in mesh_objs:
    c = src.copy()
    c.data = src.data.copy()
    bpy.context.collection.objects.link(c)
    copies.append(c)

for c in copies:
    c.select_set(True)
bpy.context.view_layer.objects.active = copies[0]

if len(copies) > 1:
    bpy.ops.object.join()

joined = bpy.context.view_layer.objects.active

bpy.ops.object.select_all(action='DESELECT')
joined.select_set(True)
bpy.context.view_layer.objects.active = joined

bpy.ops.wm.obj_export(
    filepath=out,
    export_selected_objects=True,
    global_scale=1000.0,
    forward_axis='NEGATIVE_Z',
    up_axis='Y',
    apply_modifiers=True,
    export_materials=True,
)

print("OBJ_EXPORT_DONE:", out)
print("EXISTS:", os.path.exists(out))
