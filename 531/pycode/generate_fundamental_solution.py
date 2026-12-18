"""2D outgoing Helmholtz fundamental solution, for Blender NPZ import."""

from pathlib import Path

import numpy as np
from scipy.special import hankel1

# Parameters
k = 2 * np.pi
omega = np.pi
source = np.array([0.0, 0.0])
L = 10.0
N = 161  # samples per spatial axis
T = 48  # samples per temporal period

# 1. Spatial grid X: (number of points, 3)
x = np.linspace(-L, L, N)
xx, yy = np.meshgrid(x, x, indexing="xy")
X = np.column_stack((xx.ravel(), yy.ravel(), np.zeros(N * N)))
r = np.linalg.norm(X[:, :2] - source, axis=1)

# Exclude the singular source point, not an artificial regularization.
mask = r > 1e-12
X = X[mask]
r = r[mask]

# 2. One period, without repeating the endpoint.
t = np.linspace(0, 2 * np.pi / omega, T, endpoint=False)

# 3. Outgoing fundamental solution and its time-harmonic representation.
Phi = 0.25j * hankel1(0, k * r)
U = np.exp(-1j * omega * t[:, None]) * Phi[None, :]

# 4. Complex scalar -> three-component visualization vector.
F = np.stack((U.real, U.imag, np.zeros_like(U.real)), axis=-1)

# 5. Export the existing X, t, F interface.
path = Path(__file__).with_name("fundamental_solution.npz")
np.savez_compressed(path, X=X.astype(np.float32), t=t, F=F.astype(np.float32))

print("X:", X.shape)
print("t:", t.shape)
print("F:", F.shape)
print("Amplitude range:", np.abs(Phi).min(), np.abs(Phi).max())
print("Saved:", path)
