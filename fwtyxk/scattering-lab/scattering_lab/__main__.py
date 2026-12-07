"""Entry point for source runs and PyInstaller Windows executable."""

import os
import sys
from pathlib import Path


def _configure_qt_fontdir() -> None:
    """Use Windows fonts when Qt's offscreen backend needs a font directory."""
    if sys.platform != "win32" or os.environ.get("QT_QPA_FONTDIR"):
        return
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    candidates = [Path(windir) / "Fonts"] if windir else []
    candidates.append(Path("C:/Windows/Fonts"))
    for folder in candidates:
        if folder.is_dir():
            os.environ["QT_QPA_FONTDIR"] = str(folder)
            return


def bundle_self_test() -> int:
    """Verify native SciPy/NumPy and MAT I/O inside a frozen executable."""
    from tempfile import TemporaryDirectory

    import numpy as np
    from scipy.io import loadmat

    from scattering_lab.core.bie import scattered_at, solve
    from scattering_lab.core.dataio import save_results
    from scattering_lab.core.geometry import circle, sample_boundary

    b = sample_boundary(circle, 64)
    sol = solve(b, 2.3, 10.0)
    p = np.array([[1.5, 0.3], [2.0, 0.5]])
    us = scattered_at(sol, p)
    if not np.all(np.isfinite(us)) or sol.residual > 1e-10:
        return 2
    with TemporaryDirectory() as d:
        fn = str(Path(d) / "smoke.mat")
        save_results(fn, p, us, us + 1, k=sol.k, angle_deg=sol.angle_deg)
        if not np.allclose(loadmat(fn)["u_scattered"].ravel(), us):
            return 3
    return 0


def bundle_gui_self_test() -> int:
    """Instantiate the real Qt window inside a frozen executable, without displaying it."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    _configure_qt_fontdir()

    from PySide6.QtWidgets import QApplication

    from scattering_lab.gui.main import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    valid = (
        "边界积分方程" in window.windowTitle()
        and window.run_button.isEnabled()
        and not window.export_mat_button.isEnabled()
    )
    window.close()
    return 0 if valid else 4


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(bundle_self_test())
    if "--gui-self-test" in sys.argv:
        raise SystemExit(bundle_gui_self_test())
    _configure_qt_fontdir()
    from scattering_lab.gui.main import main

    raise SystemExit(main())
