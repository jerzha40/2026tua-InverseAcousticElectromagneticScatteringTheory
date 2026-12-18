import bpy
import numpy as np
from read_npz import read_npz

# read_npz = bpy.data.texts["read_npz.py"].as_module().read_npz

# 1. 读取外部数据
path = bpy.path.abspath("//python/plane_wave.npz")
path = bpy.path.abspath(bpy.context.scene.npz_filepath)

with np.load(path, allow_pickle=False) as data:
    X = data["X"]
    t = data["t"]
    F = data["F"]

X, t, F = read_npz(path)

# 2. 创建 Mesh 数据块

# mesh = bpy.data.meshes.new("NPZ.Field.Mesh")
mesh_name = bpy.context.scene.npz_mesh_name
mesh = bpy.data.meshes.new(mesh_name)
# mesh.use_fake_user = True

mesh.from_pydata(
    X.tolist(),  # Vertices
    [],  # Edges
    [],  # Faces
)

# # 3. 创建 Object 数据块
# obj = bpy.data.objects.new("NPZ.Field", mesh)

# bpy.context.collection.objects.link(obj)

# 4. 创建向量 Attribute
attr = mesh.attributes.new(name="F", type="FLOAT_VECTOR", domain="POINT")

# 5. 写入第 0 帧的数据
m = 0

attr.data.foreach_set("vector", F[m].astype(np.float32).ravel())

mesh.update()

print("Vertices:", len(mesh.vertices))
print("Attribute:", attr.name)
print("Frame:", m)
