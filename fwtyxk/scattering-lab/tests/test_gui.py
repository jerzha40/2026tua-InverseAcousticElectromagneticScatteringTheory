"""Headless GUI smoke tests, executed on Windows in CI with PySide6 installed."""
import os
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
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
    window.quantity.setCurrentIndex(5)
    window.redraw()
    window.k.setValue(3.0)
    assert window.result is None  # stale results cannot be exported
    assert not window.export_mat_button.isEnabled()
    window.close()
