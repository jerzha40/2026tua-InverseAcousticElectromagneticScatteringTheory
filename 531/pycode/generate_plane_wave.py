from pathlib import Path

import numpy as np

N = 20

# Spatial sampling
x = np.linspace(-5, 5, 2 * N + 1)
y = np.linspace(-5, 5, 2 * N + 1)

xx, yy = np.meshgrid(x, y)

X = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)], axis=-1)

# Temporal sampling
fps = 24
T = 48
t = np.arange(T) / fps

# Wave parameters
k = np.pi / 2
omega = np.pi

# Complex wave: (T, N)
z = np.exp(1j * (k * X[None, :, 0] - omega * t[:, None]))

# Complex number -> display vector
F = np.stack([z.real, z.imag, np.zeros_like(z.real)], axis=-1).astype(np.float32)

path = Path(__file__).parent / "plane_wave.npz"

np.savez(path, X=X, t=t, F=F)

print(X.shape, t.shape, F.shape)
print("Saved:", path)
