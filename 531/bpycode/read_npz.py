import bpy
import numpy as np


def read_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return data["X"], data["t"], data["F"]


path = bpy.path.abspath("//python/field_data.npz")
path = bpy.path.abspath(bpy.context.scene.npz_filepath)
X, t, F = read_npz(path)


print(X[0])
print(t[0])
print(F[0, 0])
