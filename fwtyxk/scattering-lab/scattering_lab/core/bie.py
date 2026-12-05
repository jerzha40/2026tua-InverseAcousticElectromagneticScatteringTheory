"""2D sound-soft exterior Helmholtz scattering with a combined-field BIE.

Uses the direct smooth-boundary periodic Nyström discretization:
    u_s = (D - i*eta*S)phi,
    (1/2 I + K - i*eta*S)phi = -u_inc|boundary.
S uses Kress log-split product quadrature; K uses its smooth diagonal limit.

This solver assumes a smooth, simple, closed boundary and k>0. It is not a
high-order close-evaluation algorithm; results right beside the boundary
may be less accurate than results away from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.special import hankel1, j0

from .geometry import Boundary, is_inside

EULER_GAMMA = float(np.euler_gamma)


@dataclass(frozen=True)
class Solution:
    boundary: Boundary
    k: float
    angle_deg: float
    eta: float
    density: np.ndarray
    solve_seconds: float
    residual: float
    amplitude: float
    phase: float


def incident(
    z: np.ndarray,
    k: float,
    angle_deg: float,
    *,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    return amplitude * np.exp(
        1j
        * (
            k
            * (np.asarray(z).real * np.cos(angle) + np.asarray(z).imag * np.sin(angle))
            + phase
        )
    )


def kress_log_weights(n: int) -> np.ndarray:
    """Periodic Kress weights via inverse FFT of the log-kernel multipliers.

    For N=2m, this equals
    R_j = -(2pi/m) sum_{l=1}^{m-1} cos(l*j*2pi/N)/l
          -(pi/m²)cos(m*j*2pi/N).
    The single Nyquist mode is counted once. O(N log N) time, O(N) space.
    """
    if n < 2 or n % 2:
        raise ValueError("Kress weights require positive even N")
    modes = np.fft.fftfreq(n, d=1 / n)
    eigenvalues = np.zeros(n)
    mask = modes != 0
    eigenvalues[mask] = -2 * np.pi / np.abs(modes[mask])
    return np.fft.ifft(eigenvalues).real


def assemble_operators(boundary: Boundary, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Return Nyström S and K matrices already including quadrature weights."""
    if k <= 0 or not np.isfinite(k):
        raise ValueError("波数 k 必须为正。")
    b = boundary
    n = len(b.z)
    h = b.dt
    diff = b.z[:, None] - b.z[None, :]
    r = np.abs(diff)
    np.fill_diagonal(r, 1.0)  # temporary: diagonal replaced analytically

    # Single layer: G = -J0(kr)/(4pi)*log(4sin²((t-s)/2)) + smooth.
    idx = np.arange(n)
    q = idx[:, None] - idx[None, :]
    logterm = np.zeros((n, n), dtype=float)
    mask = q != 0
    logterm[mask] = np.log(4 * np.sin(np.pi * q[mask] / n) ** 2)
    J = j0(k * r)
    np.fill_diagonal(J, 1.0)  # J0(0)=1 for the logarithmic diagonal
    G = 0.25j * hankel1(0, k * r)
    regular = G + (J / (4 * np.pi)) * logterm
    regular[np.diag_indices(n)] = 0.25j - (np.log(k * b.speed / 2) + EULER_GAMMA) / (
        2 * np.pi
    )
    R = kress_log_weights(n)[np.mod(q, n)]
    S = (-R * J / (4 * np.pi) + h * regular) * b.speed[None, :]

    # Double layer: dG/dn_y = (ik/4)H1(kr) ((x-y).n_y)/r.
    dot = np.real(diff * np.conj(b.normal[None, :]))
    K_density = (0.25j * k) * hankel1(1, k * r) * dot / r
    K = h * K_density * b.speed[None, :]
    # Limit (including |gamma'|) = -cross(gamma',gamma'')/(4pi|gamma'|²).
    cross = np.imag(np.conj(b.dz) * b.ddz)
    K[np.diag_indices(n)] = h * (-cross / (4 * np.pi * b.speed**2))
    return S, K


def solve(
    boundary: Boundary,
    k: float,
    angle_deg: float,
    eta: float | None = None,
    *,
    amplitude: float = 1.0,
    phase: float = 0.0,
) -> Solution:
    tic = perf_counter()
    if eta is None:
        eta = k
    if not np.isfinite(amplitude) or amplitude < 0 or not np.isfinite(phase):
        raise ValueError("入射幅值必须为非负数，相位必须有限。")
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("耦合参数 eta 必须为正。")
    S, K = assemble_operators(boundary, k)
    operator = 0.5 * np.eye(len(boundary.z)) + K - 1j * eta * S
    rhs = -incident(boundary.z, k, angle_deg, amplitude=amplitude, phase=phase)
    density = np.linalg.solve(operator, rhs)
    rhs_norm = np.linalg.norm(rhs)
    residual = (
        float(np.linalg.norm(operator @ density - rhs) / rhs_norm) if rhs_norm else 0.0
    )
    return Solution(
        boundary,
        float(k),
        float(angle_deg),
        float(eta),
        density,
        perf_counter() - tic,
        residual,
        amplitude,
        phase,
    )


def scattered_at(
    solution: Solution,
    points: np.ndarray,
    *,
    chunk_size: int = 1024,
    mask_interior: bool = True,
) -> np.ndarray:
    """Scattered wave at arbitrary (M,2) points; interior is marked NaN."""
    if chunk_size < 1:
        raise ValueError("chunk_size 必须为正整数。")
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.all(np.isfinite(pts)):
        raise ValueError("观测点必须是 M×2 有限实数坐标数组。")
    b = solution.boundary
    out = np.empty(len(pts), dtype=complex)
    interior = is_inside(pts, b) if mask_interior else np.zeros(len(pts), bool)
    out[interior] = np.nan + 1j * np.nan
    ids = np.flatnonzero(~interior)
    w = b.dt * b.speed * solution.density
    for start in range(0, len(ids), chunk_size):
        ii = ids[start : start + chunk_size]
        z = pts[ii, 0] + 1j * pts[ii, 1]
        diff = z[:, None] - b.z[None, :]
        r = np.abs(diff)
        # Avoid dividing by zero for points exactly on sampling nodes.
        if np.any(r < 1e-12):
            raise ValueError("观测点落在离散边界节点上，请稍微远离边界。")
        dot = np.real(diff * np.conj(b.normal[None, :]))
        SL = 0.25j * hankel1(0, solution.k * r)
        DL = 0.25j * solution.k * hankel1(1, solution.k * r) * dot / r
        out[ii] = (DL - 1j * solution.eta * SL) @ w
    return out


def total_at(solution: Solution, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    return scattered_at(solution, pts) + incident(
        pts[:, 0] + 1j * pts[:, 1],
        solution.k,
        solution.angle_deg,
        amplitude=solution.amplitude,
        phase=solution.phase,
    )


def grid_points(boundary: Boundary, count: int, margin: float = 1.15):
    if count < 40 or count > 401:
        raise ValueError("绘图网格规模应在 40 到 401 之间。")
    center = (
        (np.min(boundary.z.real) + np.max(boundary.z.real)) / 2,
        (np.min(boundary.z.imag) + np.max(boundary.z.imag)) / 2,
    )
    radius = max(np.ptp(boundary.z.real), np.ptp(boundary.z.imag)) * margin
    # Plot region spans roughly 2.3 times the diameter of the obstacle.
    xs = np.linspace(center[0] - radius, center[0] + radius, count)
    ys = np.linspace(center[1] - radius, center[1] + radius, count)
    X, Y = np.meshgrid(xs, ys)
    return X, Y, np.column_stack((X.ravel(), Y.ravel()))
