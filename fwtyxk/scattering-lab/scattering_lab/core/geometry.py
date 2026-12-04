"""Smooth, counter-clockwise, 2D boundary sampling."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Boundary:
    z: np.ndarray  # complex nodes in counter-clockwise order
    dz: np.ndarray  # derivative wrt parameter t
    ddz: np.ndarray  # second derivative wrt t
    speed: np.ndarray
    normal: np.ndarray  # complex outward unit normals
    dt: float


def circle(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.cos(t), np.sin(t)


def ellipse(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 1.15 * np.cos(t), 0.65 * np.sin(t)


def _ensure_simple_polygon(z: np.ndarray) -> None:
    """Reject self intersections of non-adjacent sampled polygon edges.

    This is a geometric input guard, not a proof of smoothness between nodes.
    Vectorized O(N²) test is acceptable for the N<=512 teaching app.
    """
    x, y = z.real, z.imag
    ax, ay = x[:, None], y[:, None]
    bx, by = np.roll(x, -1)[:, None], np.roll(y, -1)[:, None]
    cx, cy = x[None, :], y[None, :]
    dx, dy = np.roll(x, -1)[None, :], np.roll(y, -1)[None, :]

    def cross(px, py, qx, qy):
        return px * qy - py * qx

    abx, aby = bx - ax, by - ay
    cdx, cdy = dx - cx, dy - cy
    t1 = cross(abx, aby, cx - ax, cy - ay)
    t2 = cross(abx, aby, dx - ax, dy - ay)
    t3 = cross(cdx, cdy, ax - cx, ay - cy)
    t4 = cross(cdx, cdy, bx - cx, by - cy)
    crossing = (t1 * t2 < -1e-14) & (t3 * t4 < -1e-14)
    i = np.arange(len(z))
    adjacent = (np.abs(i[:, None] - i[None, :]) <= 1) | (
        np.abs(i[:, None] - i[None, :]) == len(z) - 1
    )
    if np.any(crossing & ~adjacent):
        raise ValueError("障碍物边界出现自交；请使用简单闭合曲线。")


def sample_boundary(func, n: int) -> Boundary:
    if n < 32 or n % 2:
        raise ValueError("边界离散点数 N 必须为不小于 32 的偶数。")
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x, y = func(t)
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != (n,) or y.shape != (n,) or not np.all(np.isfinite(x + y)):
        raise ValueError("boundary(t) 必须返回长度为 N 的有限实数数组 (x, y)。")
    z = x + 1j * y
    # Automatically change orientation to counter-clockwise.
    area2 = np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))
    if abs(area2) < 1e-8:
        raise ValueError("边界围成的面积太小，或曲线无效。")
    if area2 < 0:
        z = z[::-1]
    _ensure_simple_polygon(z)
    # Differentiation by FFT is accurate for smooth periodic parameterizations.
    modes = np.fft.fftfreq(n, d=1 / n)
    dz = np.fft.ifft(1j * modes * np.fft.fft(z))
    ddz = np.fft.ifft(-(modes**2) * np.fft.fft(z))
    speed = np.abs(dz)
    if np.min(speed) <= 1e-5 or np.max(speed) / np.min(speed) > 1e4:
        raise ValueError("边界参数化存在零速点或严重的参数退化。")
    normal = -1j * dz / speed
    return Boundary(z, dz, ddz, speed, normal, 2 * np.pi / n)


def load_boundary_function(filename: str):
    """Load a TRUSTED local Python file defining boundary(t). Code is executed."""
    path = Path(filename).resolve()
    if path.suffix.lower() != ".py" or not path.is_file():
        raise ValueError("请提供存在的 .py 边界函数文件。")
    spec = importlib.util.spec_from_file_location("scattering_user_boundary", path)
    if spec is None or spec.loader is None:
        raise ValueError("无法加载边界函数模块。")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, "boundary", None)
    if not callable(func):
        raise ValueError("文件必须定义函数 boundary(t)，返回 (x, y)。")
    return func


def is_inside(points: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Ray casting inside a closed polygon (boundary samples)."""
    pts = np.asarray(points, dtype=float)
    x, y = pts[:, 0], pts[:, 1]
    zx, zy = boundary.z.real, boundary.z.imag
    inside = np.zeros(len(pts), dtype=bool)
    for j in range(len(zx)):
        i = (j + 1) % len(zx)
        crossing = (zy[j] > y) != (zy[i] > y)
        xhit = (zx[i] - zx[j]) * (y - zy[j]) / (zy[i] - zy[j] + 1e-300) + zx[j]
        inside ^= crossing & (x < xhit)
    return inside
