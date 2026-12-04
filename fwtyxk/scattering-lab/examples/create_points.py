"""Creates observation MAT and CSV files for the GUI import demo."""

from pathlib import Path

import numpy as np
from scipy.io import savemat

folder = Path(__file__).parent
p = np.column_stack((np.linspace(-2, 2, 81), np.full(81, 1.6)))
savemat(folder / "sample_points.mat", {"points": p})
np.savetxt(folder / "sample_points.csv", p, delimiter=",", header="x,y", comments="")
print("Created sample_points.mat and sample_points.csv")
