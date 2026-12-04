"""Example: smooth star-shaped boundary. Use only locally trusted .py files."""

import numpy as np


def boundary(t):
    rho = 1.0 + 0.13 * np.cos(5 * t)
    return rho * np.cos(t), rho * np.sin(t)
