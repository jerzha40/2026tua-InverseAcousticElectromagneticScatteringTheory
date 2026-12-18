import bpy
import numpy as np

# 读取数据，只读取一次
path = bpy.path.abspath("//python/plane_wave.npz")
path = bpy.path.abspath(bpy.context.scene.npz_filepath)

with np.load(path, allow_pickle=False) as data:
    F = np.ascontiguousarray(data["F"], dtype=np.float32)

T = F.shape[0]


# 时间轴更新函数
def update_npz_field(scene):

    # obj = scene.objects.get("NPZ.Field")
    # if obj is None or obj.mode != "OBJECT":
    #     return

    # mesh = obj.data

    mesh_name = bpy.context.scene.npz_mesh_name
    mesh = bpy.data.meshes.get(mesh_name)
    attr = mesh.attributes.get("F")

    if attr is None or len(attr.data) != F.shape[1]:
        return

    # Blender 帧编号 → NumPy 时间指标
    m = (scene.frame_current - scene.frame_start) % T

    # 批量更新向量属性
    attr.data.foreach_set("vector", F[m].ravel())

    mesh.update()


# 清除之前注册的同名 Handler，防止重复运行
handlers = bpy.app.handlers.frame_change_pre

for h in list(handlers):
    if h.__name__ == "update_npz_field":
        handlers.remove(h)

# 注册 Handler
handlers.append(update_npz_field)

# 立即更新当前帧
update_npz_field(bpy.context.scene)

print("NPZ animation registered:", T, "frames")
