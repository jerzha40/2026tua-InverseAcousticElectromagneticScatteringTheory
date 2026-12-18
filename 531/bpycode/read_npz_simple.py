import bpy
import numpy as np

path = bpy.path.abspath("//python/field_data.npz")

data = np.load(path, allow_pickle=False)
print(data.files)

X = data["X"]
t = data["t"]
F = data["F"]

print(X[0])
print(t[0])
print(F[0, 0])