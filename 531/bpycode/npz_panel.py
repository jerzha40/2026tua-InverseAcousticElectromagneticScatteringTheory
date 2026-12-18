bl_info = {
    "name": "NPZ Data Panel",
    "author": "Playground School",
    "version": (0, 2, 0),
    "blender": (4, 5, 0),
    "location": "3D Viewport > Sidebar > NPZ",
    "description": "A minimal file path and mesh name input for NPZ data",
    "category": "3D View",
}

import bpy
from bpy.props import StringProperty


class VIEW3D_PT_npz_data(bpy.types.Panel):
    bl_label = "NPZ Data"
    bl_idname = "VIEW3D_PT_npz_data"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NPZ"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.scene, "npz_filepath", text="File Path")
        layout.prop(context.scene, "npz_mesh_name", text="Mesh Name")


def register():
    # Allow repeated Run Script during development.
    old_panel = getattr(bpy.types, "VIEW3D_PT_npz_data", None)
    if old_panel is not None:
        bpy.utils.unregister_class(old_panel)

    if not hasattr(bpy.types.Scene, "npz_filepath"):
        bpy.types.Scene.npz_filepath = StringProperty(
            name="File Path",
            description="Path to a NumPy NPZ file",
            subtype="FILE_PATH",
            options={'PATH_SUPPORTS_BLEND_RELATIVE'},
            default="",
        )

    if not hasattr(bpy.types.Scene, "npz_mesh_name"):
        bpy.types.Scene.npz_mesh_name = StringProperty(
            name="Mesh Name",
            description="Name of the mesh data-block to create",
            default="NPZ.Field.Mesh",
        )

    bpy.utils.register_class(VIEW3D_PT_npz_data)


def unregister():
    panel = getattr(bpy.types, "VIEW3D_PT_npz_data", None)
    if panel is not None:
        bpy.utils.unregister_class(panel)

    if hasattr(bpy.types.Scene, "npz_filepath"):
        del bpy.types.Scene.npz_filepath

    if hasattr(bpy.types.Scene, "npz_mesh_name"):
        del bpy.types.Scene.npz_mesh_name


if __name__ == "__main__":
    register()
