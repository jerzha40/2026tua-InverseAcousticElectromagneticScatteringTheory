"""Lesson 1: compare a numerical BIE solution to the exact Fourier-Bessel series."""

import numpy as np
from scipy.special import hankel1, jv

from scattering_lab.core.bie import scattered_at, solve
from scattering_lab.core.geometry import circle, sample_boundary


def analytical_scattered(z, k, angle_deg, terms=25):
    r = np.abs(z)
    theta = np.angle(z) - np.deg2rad(angle_deg)
    out = np.zeros_like(z, dtype=complex)
    for n in range(-terms, terms + 1):
        out -= (
            (1j) ** n
            * jv(n, k)
            / hankel1(n, k)
            * hankel1(n, k * r)
            * np.exp(1j * n * theta)
        )
    return out


def main():
    k = 2.3
    angle_deg = 35.0
    z = np.array([1.5 + 0j, 1.9 + 0.8j, -1.7 + 0.4j, -2.0 - 1.6j])
    exact = analytical_scattered(z, k, angle_deg)
    for n in (32, 48, 64, 96, 128):
        boundary = sample_boundary(circle, n)
        solution = solve(boundary, k, angle_deg)
        approx = scattered_at(solution, np.column_stack((z.real, z.imag)))
        err = np.max(np.abs(approx - exact))
        print(
            f"N={n:3d}  max absolute field error={err:.4e}  "
            f"linear residual={solution.residual:.2e}"
        )


if __name__ == "__main__":
    main()
