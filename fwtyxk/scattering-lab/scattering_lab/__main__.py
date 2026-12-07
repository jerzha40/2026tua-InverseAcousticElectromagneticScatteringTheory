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
    from scipy.io import loadmat, savemat

    from scattering_lab.core.bie import scattered_at, solve, total_at
    from scattering_lab.core.dataio import load_points, save_results
    from scattering_lab.core.geometry import circle, load_boundary_function, sample_boundary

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
        # Exercise custom Python loading and both public input formats in the bundle.
        root = Path(d)
        custom = root / "custom.py"
        custom.write_text(
            "import numpy as np\n"
            "def boundary(t):\n"
            "    r = 1 + .25*np.cos(3*t)\n"
            "    return r*np.cos(t), r*np.sin(t)\n",
            encoding="utf-8",
        )
        b = sample_boundary(load_boundary_function(str(custom)), 64)
        sol = solve(b, 3.2, 37., 2.8, amplitude=1.7, phase=.4)
        p = np.array([[-2., 2.], [0., 2.], [2., 2.], [0., 0.]])
        csv, mat = root / "points.csv", root / "points.mat"
        np.savetxt(csv, p, delimiter=",", header="x,y", comments="")
        savemat(mat, {"points": p})
        if sol.residual > 1e-10:
            return 5
        us, ut = scattered_at(sol, p), total_at(sol, p)
        if not (np.isfinite(us[:3]).all() and np.isnan(us[3])):
            return 6
        for source in (csv, mat):
            points = load_points(str(source))
            if not np.array_equal(points, p):
                return 7
            out = root / "roundtrip.mat"
            save_results(str(out), points, scattered_at(sol, points),
                         total_at(sol, points), k=sol.k, angle_deg=sol.angle_deg)
            saved = loadmat(out)
            if not np.array_equal(load_points(str(out)), p):
                return 8
            for key, expected in (("u_scattered", us), ("u_total", ut)):
                if not np.iscomplexobj(saved[key]) or not np.allclose(
                    saved[key].ravel(), expected, equal_nan=True
                ):
                    return 9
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
