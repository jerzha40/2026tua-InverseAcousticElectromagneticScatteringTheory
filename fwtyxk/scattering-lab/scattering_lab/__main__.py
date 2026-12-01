"""Entry point for source runs and PyInstaller Windows executable."""
import sys


def bundle_self_test() -> int:
    """Verify native SciPy/NumPy and MAT I/O inside a frozen executable."""
    from tempfile import TemporaryDirectory
    from pathlib import Path
    import numpy as np
    from scipy.io import loadmat
    from scattering_lab.core.geometry import circle, sample_boundary
    from scattering_lab.core.bie import solve, scattered_at
    from scattering_lab.core.dataio import save_results

    b = sample_boundary(circle, 64)
    sol = solve(b, 2.3, 10.0)
    p = np.array([[1.5, 0.3], [2.0, 0.5]])
    us = scattered_at(sol, p)
    if not np.all(np.isfinite(us)) or sol.residual > 1e-10:
        return 2
    with TemporaryDirectory() as d:
        fn = str(Path(d) / 'smoke.mat')
        save_results(fn, p, us, us+1, k=sol.k, angle_deg=sol.angle_deg)
        if not np.allclose(loadmat(fn)['u_scattered'].ravel(), us):
            return 3
    return 0


if __name__ == '__main__':
    if '--self-test' in sys.argv:
        raise SystemExit(bundle_self_test())
    from scattering_lab.gui.main import main
    raise SystemExit(main())
