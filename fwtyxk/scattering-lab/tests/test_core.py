import numpy as np
from scipy.special import jv, hankel1
from scipy.io import loadmat

from scattering_lab.core.geometry import sample_boundary, circle, ellipse, is_inside
from scattering_lab.core.bie import (solve, scattered_at, incident, kress_log_weights,
                                      assemble_operators)
from scattering_lab.core.dataio import load_points, save_results


def exact_circle_scattered(z, k, radius=1., angle_deg=0., terms=22):
    r = np.abs(z)
    theta = np.angle(z) - np.deg2rad(angle_deg)
    result = np.zeros_like(z, dtype=complex)
    for n in range(-terms, terms+1):
        result -= (1j)**n*jv(n, k*radius)/hankel1(n, k*radius)*hankel1(n, k*r)*np.exp(1j*n*theta)
    return result


def test_kress_constant_integral_zero():
    for n in (32, 64, 128):
        assert abs(kress_log_weights(n).sum()) < 1e-10


def test_bie_circle_against_exact_series():
    b = sample_boundary(circle, 96)
    sol = solve(b, k=2.3, angle_deg=35)
    assert sol.residual < 1e-11
    z = np.array([1.5+0.0j, 1.9+0.8j, -1.7+0.4j, -2.0-1.6j])
    pts = np.column_stack((z.real, z.imag))
    error = np.max(np.abs(scattered_at(sol, pts) - exact_circle_scattered(z, 2.3, angle_deg=35)))
    assert error < 2e-5, error


def test_boundary_exterior_masks_interior():
    b = sample_boundary(ellipse, 64)
    inside = is_inside(np.array([[0, 0], [1.8, 0], [0, 1.0]]), b)
    assert inside.tolist() == [True, False, False]
    sol = solve(b, 3.2, 15.)
    val = scattered_at(sol, np.array([[0., 0.], [1.8, 0.]]))
    assert np.isnan(val[0]) and np.isfinite(val[1])


def test_mat_roundtrip(tmp_path):
    p = np.array([[2., 0.], [3., 1.]])
    file = tmp_path/'result.mat'
    us = np.array([1+2j, 3+4j])
    save_results(str(file), p, us, us+1, k=2., angle_deg=10.)
    m = loadmat(file)
    assert np.allclose(load_points(str(file)), p)
    assert np.allclose(m['u_scattered'].ravel(), us)
    assert np.iscomplexobj(m['u_scattered'])


def test_circle_refinement_improves_error():
    z = np.array([1.5+0.0j, 1.9+0.8j, -1.7+0.4j, -2.0-1.6j])
    pts = np.column_stack((z.real, z.imag))
    exact = exact_circle_scattered(z, k=2.3, angle_deg=35)
    errors = []
    for n in (32, 64, 128):
        sol = solve(sample_boundary(circle, n), k=2.3, angle_deg=35)
        errors.append(float(np.max(np.abs(scattered_at(sol, pts)-exact))))
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 2e-6


def test_reversed_boundary_is_counterclockwise():
    def clockwise(t):
        return np.cos(t), -np.sin(t)

    boundary = sample_boundary(clockwise, 64)
    assert np.mean(np.real(boundary.z * np.conj(boundary.normal))) > 0.9
    assert np.max(np.abs(boundary.speed - 1)) < 1e-10


def test_self_intersecting_obstacle_is_rejected():
    import pytest

    def bowtie(t):
        return np.cos(t), np.sin(2*t) + 0.2

    with pytest.raises(ValueError, match='自交|面积'):
        sample_boundary(bowtie, 64)


def test_zero_amplitude_has_zero_field():
    boundary = sample_boundary(circle, 64)
    sol = solve(boundary, k=3., angle_deg=0, amplitude=0)
    assert sol.residual == 0
    assert np.allclose(scattered_at(sol, np.array([[2., 0.], [3., 1.]])), 0)


def test_examples_custom_boundary_file():
    from pathlib import Path
    from scattering_lab.core.geometry import load_boundary_function

    file = Path(__file__).resolve().parents[1] / 'examples' / 'obstacle.py'
    func = load_boundary_function(str(file))
    b = sample_boundary(func, 64)
    assert len(b.z) == 64
    assert np.isfinite(b.speed).all()

def test_sampled_polygon_validation():
    import pytest
    from scattering_lab.core.geometry import _ensure_simple_polygon

    valid = [
        [0, 2, 2+2j, 2j],  # square
        [0, 3, 3+3j, 1+1j, 3j],  # concave but simple
    ]
    invalid = [
        [0, 2+2j, 2j, 2],  # crossing
        [0, 2, 2+2j, 1+1j, 2j, 1+1j],  # self-touch
        [0, 3, 1, 1+2j, 2j],  # overlapping adjacent edges
        [0, 2, 2, 2+2j, 2j],  # zero-length edge
    ]
    for points in valid:
        _ensure_simple_polygon(np.array(points, dtype=complex))
    for points in invalid:
        with pytest.raises(ValueError):
            _ensure_simple_polygon(np.array(points, dtype=complex))


def test_kress_fft_matches_explicit_formula():
    for n in (2, 4, 6, 32, 48, 96, 128, 512):
        m = n // 2
        j = np.arange(n)
        ell = np.arange(1, m)
        expected = -(2 * np.pi / m) * np.sum(
            np.cos(2 * np.pi * np.outer(j, ell) / n) / ell[None, :],
            axis=1,
        ) - (np.pi / m**2) * np.cos(np.pi * j)
        np.testing.assert_allclose(kress_log_weights(n), expected, atol=2e-14, rtol=0)


def test_kress_fourier_multipliers():
    for n in (32, 48, 128):
        modes = np.fft.fftfreq(n, d=1 / n)
        expected = np.zeros(n)
        mask = modes != 0
        expected[mask] = -2 * np.pi / np.abs(modes[mask])
        np.testing.assert_allclose(
            np.fft.fft(kress_log_weights(n)), expected, atol=2e-14, rtol=0
        )


def test_kress_rejects_invalid_size():
    import pytest

    for n in (-2, 0, 1, 3):
        with pytest.raises(ValueError):
            kress_log_weights(n)
