"""MAT/CSV observation input and complex-valued MAT result export."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


def load_points(path: str) -> np.ndarray:
    name = Path(path)
    if name.suffix.lower() == ".csv":
        try:
            data = np.loadtxt(name, delimiter=",", ndmin=2)
        except ValueError:
            data = np.loadtxt(name, delimiter=",", skiprows=1, ndmin=2)
    elif name.suffix.lower() == ".mat":
        mat = loadmat(name)
        if "points" in mat:
            data = np.asarray(mat["points"])
        elif "observation_points" in mat:
            data = np.asarray(mat["observation_points"])
        elif "x" in mat:
            x = np.asarray(mat["x"]).ravel()
            y = np.asarray(mat.get("y", np.zeros_like(x))).ravel()
            data = np.column_stack((x, y))
        else:
            raise ValueError("MAT 文件必须包含 points(M×2)，或 x 和 y。")
    else:
        raise ValueError("仅支持 .mat 或 .csv 格式。")
    data = np.asarray(data, dtype=float)
    if (
        data.ndim != 2
        or data.shape[1] != 2
        or not len(data)
        or not np.all(np.isfinite(data))
    ):
        raise ValueError("观测点格式应为 M×2 实数数组，每行为 x,y。")
    return data


def save_results(
    path: str,
    points: np.ndarray,
    u_scattered: np.ndarray,
    u_total: np.ndarray,
    *,
    k: float,
    angle_deg: float,
    method: str = "BIE-CFIE",
):
    """Saving NaNs for any points inside the obstacle is intentional."""
    p = np.asarray(points, dtype=float)
    us, ut = np.asarray(u_scattered, complex), np.asarray(u_total, complex)
    if p.ndim != 2 or p.shape[1] != 2 or us.shape != (len(p),) or ut.shape != (len(p),):
        raise ValueError("观测点与波场数组长度不一致。")
    savemat(
        path,
        {
            "points": p,
            "x": p[:, 0, None],
            "y": p[:, 1, None],
            "u": us[:, None],  # explicit alias: scattered field
            "u_scattered": us[:, None],
            "u_total": ut[:, None],
            "field_type": "u = u_scattered (sound-soft exterior)",
            "method": method,
            "k": float(k),
            "angle_deg": float(angle_deg),
        },
        do_compression=True,
    )
