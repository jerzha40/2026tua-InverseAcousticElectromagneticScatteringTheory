from pathlib import Path

import numpy as np


def field(X, t):
    """Clockwise rotation field with time-dependent orientation."""
    x = X[None, :, 0]
    y = X[None, :, 1]
    theta = np.pi * t[:, None]
    Fx = y * np.cos(theta) + x * np.sin(theta)
    Fy = y * np.sin(theta) - x * np.cos(theta)
    Fz = np.zeros_like(Fx)
    return np.stack((Fx, Fy, Fz), axis=-1)


# Space sampling: XY plane, spacing 0.5.
x = np.linspace(-5, 5, 21)
y = np.linspace(-5, 5, 21)
xx, yy = np.meshgrid(x, y, indexing="xy")
X = np.stack((xx, yy, np.zeros_like(xx)), axis=-1).reshape(-1, 3)

# Time sampling: 2-second loop at 24 FPS (endpoint excluded).
fps = 24
t = np.arange(2 * fps) / fps

F = field(X, t)
output = Path(__file__).with_name("field_data.npz")
np.savez(output, X=X.astype(np.float32), t=t, F=F.astype(np.float32))
print("X:", X.shape)
print("t:", t.shape)
print("F:", F.shape)
print("Saved:", output)
