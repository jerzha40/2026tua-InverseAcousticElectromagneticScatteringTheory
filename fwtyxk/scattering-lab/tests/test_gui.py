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
