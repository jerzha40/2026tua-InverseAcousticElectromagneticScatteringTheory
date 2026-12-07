"""Regression tests for the public boundary and observation-file interfaces."""

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from scattering_lab.core.bie import incident, scattered_at, solve, total_at
from scattering_lab.core.dataio import load_points, save_results
from scattering_lab.core.geometry import load_boundary_function, sample_boundary


POINTS = np.array([[-2., 2.], [0., 2.], [2., 2.], [0., 0.]])


@pytest.mark.parametrize("layout", ["csv_header", "csv_plain", "points",
                                     "observation_points", "xy", "x_only"])
def test_observation_input_formats(tmp_path, layout):
    expected = POINTS.copy()
    if layout.startswith("csv"):
        path = tmp_path / "points.csv"
        kwargs = {"header": "x,y", "comments": ""} if layout == "csv_header" else {}
        np.savetxt(path, expected, delimiter=",", **kwargs)
    else:
        path = tmp_path / "points.mat"
        if layout == "xy":
            data = {"x": expected[:, 0, None], "y": expected[:, 1][None, :]}
        elif layout == "x_only":
            expected[:, 1] = 0
            data = {"x": expected[:, 0]}
        else:
            data = {layout: expected}
        savemat(path, data)
    np.testing.assert_array_equal(load_points(str(path)), expected)


@pytest.mark.parametrize("payload", [
    "x,y\n1,2,3\n", "x,y\n1,nan\n", "x,y\n1,inf\n", "x,y\n",
])
def test_bad_csv_rejected(tmp_path, payload):
    path = tmp_path / "bad.csv"
    path.write_text(payload, encoding="utf-8")
    with pytest.raises(ValueError):
        load_points(str(path))


@pytest.mark.parametrize("data", [
    {"unrelated": np.ones((2, 2))},
    {"points": np.ones((2, 3))},
    {"points": np.array([[1., np.nan]])},
    {"x": np.arange(2), "y": np.arange(3)},
])
def test_bad_mat_rejected(tmp_path, data):
    path = tmp_path / "bad.mat"
    savemat(path, data)
    with pytest.raises(ValueError):
        load_points(str(path))


def test_custom_boundary_csv_mat_export_roundtrip(tmp_path):
    boundary_file = tmp_path / "custom.py"
    boundary_file.write_text(
        "import numpy as np\n"
        "def boundary(t):\n"
        "    r = 1 + .25*np.cos(3*t)\n"
        "    return r*np.cos(t), r*np.sin(t)\n",
        encoding="utf-8",
    )
    b = sample_boundary(load_boundary_function(str(boundary_file)), 96)
    assert np.ptp(np.abs(b.z)) > .4
    csv = tmp_path / "input.csv"
    mat = tmp_path / "input.mat"
    np.savetxt(csv, POINTS, delimiter=",", header="x,y", comments="")
    savemat(mat, {"points": POINTS})
    sol = solve(b, 3.2, 37., 2.8, amplitude=1.7, phase=.4)
    assert sol.residual < 1e-10
    outputs = []
    for source in (csv, mat):
        p = load_points(str(source))
        us = scattered_at(sol, p)
        ut = total_at(sol, p)
        assert np.isfinite(us[:3]).all() and np.isnan(us[3])
        assert np.isfinite(ut[:3]).all() and np.isnan(ut[3])
        assert np.max(np.abs(us[:3].imag)) > 1e-6
        ui = incident(p[:, 0] + 1j*p[:, 1], 3.2, 37., amplitude=1.7, phase=.4)
        np.testing.assert_allclose(ut, us + ui, equal_nan=True)
        out = tmp_path / (source.suffix[1:] + "_result.mat")
        save_results(str(out), p, us, ut, k=sol.k, angle_deg=sol.angle_deg)
        saved = loadmat(out)
        np.testing.assert_array_equal(load_points(str(out)), POINTS)
        np.testing.assert_array_equal(saved["x"].ravel(), p[:, 0])
        np.testing.assert_array_equal(saved["y"].ravel(), p[:, 1])
        for key, expected in (("u", us), ("u_scattered", us), ("u_total", ut)):
            assert saved[key].shape == (len(p), 1)
            assert np.iscomplexobj(saved[key])
            np.testing.assert_allclose(saved[key].ravel(), expected, equal_nan=True)
        assert saved["k"].item() == 3.2
        assert saved["angle_deg"].item() == 37.
        assert saved["method"].item() == "BIE-CFIE"
        outputs.append(saved)
    for key in ("points", "u_scattered", "u_total"):
        np.testing.assert_allclose(outputs[0][key], outputs[1][key], equal_nan=True)


def test_invalid_boundary_file_and_export_shape(tmp_path):
    path = tmp_path / "missing_function.py"
    path.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_boundary_function(str(path))
    with pytest.raises(ValueError):
        save_results(str(tmp_path / "bad.mat"), POINTS, np.zeros(2),
                     np.zeros(2), k=1., angle_deg=0.)
