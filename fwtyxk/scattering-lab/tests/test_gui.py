"""Headless GUI smoke tests, executed on Windows in CI with PySide6 installed."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
import numpy as np
qt = pytest.importorskip('PySide6')
from PySide6.QtWidgets import QApplication
from scattering_lab.gui.main import MainWindow, ComputeParams, ComputeWorker


def test_gui_controls_and_solver_pipeline():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    assert '时谐声软障碍散射问题' in window.windowTitle()
    assert window.export_mat_button.isEnabled() is False
    assert window.run_button.isEnabled() is True
    p = ComputeParams(k=2.3, angle_deg=20.0, n=48, grid_n=61,
                      geometry_name='圆形', boundary_file='', observation_points=None,
                      amplitude=1.0, phase=0.0, eta=None)
    seen, errs = [], []
    worker = ComputeWorker(p)
    worker.done.connect(lambda data: seen.append(data))
    worker.error.connect(lambda detail: errs.append(detail))
    worker.run()  # synchronous for deterministic GUI test; real app uses QThread
    assert not errs, errs
    assert seen and seen[0]['us'].shape == (61, 61)
    window.on_compute_done(seen[0])
    assert window.export_mat_button.isEnabled()
    assert window.table.rowCount() == 150
    r = seen[0]
    assert window.quantity.count() == 9
    expected_ui = np.exp(1j * p.k * (
        r['X'] * np.cos(np.deg2rad(p.angle_deg)) +
        r['Y'] * np.sin(np.deg2rad(p.angle_deg))))
    np.testing.assert_allclose(r['ui'], expected_ui)
    np.testing.assert_allclose(r['ut'], r['us'] + r['ui'], equal_nan=True)
    for index in range(9):
        window.quantity.setCurrentIndex(index)
        window.redraw()
        window.canvas.draw()
        field = r[('us', 'ut', 'ui')[index // 3]]
        expected = (np.real(field), np.imag(field), np.abs(field))[index % 3]
        image = window.fig.axes[0].images[0].get_array()
        np.testing.assert_allclose(np.ma.filled(image, np.nan),
                                   expected, equal_nan=True)
        assert len(window.fig.axes[0].patches) == (0 if index >= 6 else 1)
    assert window.result is r  # switching plots does not recompute the solution
    window.k.setValue(4.0)
    assert window.result is None  # stale results cannot be exported
    assert not window.export_mat_button.isEnabled()
    window.close()


def test_gui_custom_boundary_import_export(tmp_path, monkeypatch):
    """Exercise the actual file actions, bypassing only native file dialogs."""
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from scipy.io import loadmat, savemat

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.n.setValue(64)
    window.grid_n.setValue(61)
    window.k.setValue(3.2)
    window.angle.setValue(37.)
    window.amplitude, window.phase, window.eta = 1.7, .4, 2.8
    boundary = tmp_path / "custom.py"
    boundary.write_text(
        "import numpy as np\n"
        "def boundary(t):\n"
        "    r = 1 + .25*np.cos(3*t)\n"
        "    return r*np.cos(t), r*np.sin(t)\n", encoding="utf-8"
    )
    points = np.array([[-2., 2.], [0., 2.], [2., 2.], [0., 0.]])
    csv, mat = tmp_path / "input.csv", tmp_path / "input.mat"
    np.savetxt(csv, points, delimiter=",", header="x,y", comments="")
    savemat(mat, {"points": points})

    def fail_dialog(*args, **kwargs):
        pytest.fail(str(args[1:]))

    monkeypatch.setattr(QMessageBox, "warning", fail_dialog)
    monkeypatch.setattr(QMessageBox, "critical", fail_dialog)
    monkeypatch.setattr(QFileDialog, "getOpenFileName",
                        lambda *args: (str(boundary), ""))
    try:
        window.select_boundary()
        assert window.boundary_file == str(boundary)
        assert window.shape.currentIndex() == 2
        assert window.fig.axes[0].patches
        saved = []
        for source in (csv, mat):
            monkeypatch.setattr(QFileDialog, "getOpenFileName",
                                lambda *args: (str(source), ""))
            window.import_points()
            np.testing.assert_array_equal(window.observation_points, points)
            assert not window.export_mat_button.isEnabled()
            p = ComputeParams(k=window.k.value(), angle_deg=window.angle.value(),
                              n=window.n.value(), grid_n=window.grid_n.value(),
                              geometry_name=window.shape.currentText(),
                              boundary_file=window.boundary_file,
                              observation_points=window.observation_points,
                              amplitude=window.amplitude, phase=window.phase,
                              eta=window.eta)
            worker = ComputeWorker(p)
            seen, errs = [], []
            worker.done.connect(seen.append)
            worker.error.connect(errs.append)
            worker.run()
            assert not errs, errs
            assert len(seen) == 1
            r = seen[0]
            assert r["imported"]
            assert r["solution"].residual < 1e-10
            assert np.isfinite(r["obs_us"][:3]).all()
            assert np.isnan(r["obs_us"][3])
            window.on_compute_done(r)
            assert window.table.rowCount() == len(points)
            assert window.export_mat_button.isEnabled()
            out = tmp_path / (source.suffix[1:] + "_result")
            monkeypatch.setattr(QFileDialog, "getSaveFileName",
                                lambda *args: (str(out), ""))
            window.export_mat()
            data = loadmat(str(out) + ".mat")
            np.testing.assert_array_equal(data["points"], points)
            for key, expected in (("u_scattered", r["obs_us"]),
                                  ("u_total", r["obs_ut"])):
                assert np.iscomplexobj(data[key])
                np.testing.assert_allclose(data[key].ravel(), expected, equal_nan=True)
            saved.append(data)
        for key in ("points", "u_scattered", "u_total"):
            np.testing.assert_allclose(saved[0][key], saved[1][key], equal_nan=True)
        png = tmp_path / "field"
        monkeypatch.setattr(QFileDialog, "getSaveFileName",
                            lambda *args: (str(png), ""))
        window.export_png()
        assert (tmp_path / "field.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    finally:
        window.close()
