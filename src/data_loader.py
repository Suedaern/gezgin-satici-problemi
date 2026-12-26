"""Loading and validation of the DANTZIG42 data files.

The distance matrix (intercityDistance.txt) is the only source of tour costs.
City coordinates (cityData.txt) are used exclusively for visualization.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DISTANCE_FILE = DATA_DIR / "intercityDistance.txt"
CITY_FILE = DATA_DIR / "cityData.txt"
N_CITIES = 42


class DataValidationError(ValueError):
    """Raised when an input file violates the expected format."""


def validate_distance_matrix(D: np.ndarray, n: int | None = None) -> None:
    """Check shape, finiteness, symmetry, zero diagonal and positive off-diagonal."""
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise DataValidationError(f"distance matrix must be square, got shape {D.shape}")
    if n is not None and D.shape[0] != n:
        raise DataValidationError(f"expected {n}x{n} matrix, got {D.shape}")
    if not np.all(np.isfinite(D)):
        raise DataValidationError("distance matrix contains NaN or infinity")
    if not np.array_equal(D, D.T):
        raise DataValidationError("distance matrix is not symmetric")
    if not np.all(np.diag(D) == 0):
        raise DataValidationError("distance matrix diagonal must be zero")
    off = ~np.eye(D.shape[0], dtype=bool)
    if not np.all(D[off] > 0):
        raise DataValidationError("off-diagonal distances must be strictly positive")


def load_distance_matrix(path: Path | str = DISTANCE_FILE, n: int | None = N_CITIES) -> np.ndarray:
    """Parse a whitespace-separated square matrix and validate it."""
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                rows.append([float(tok) for tok in line.split()])
            except ValueError as exc:
                raise DataValidationError(f"non-numeric value on line {line_no}") from exc
    if not rows or len({len(r) for r in rows}) != 1:
        raise DataValidationError("rows of the distance matrix have inconsistent lengths")
    D = np.array(rows, dtype=float)
    validate_distance_matrix(D, n)
    return D


def load_coordinates(path: Path | str = CITY_FILE, n: int = N_CITIES) -> np.ndarray:
    """Return an (n, 2) array whose row k holds the coordinates of city ID k+1.

    Rows are mapped explicitly via the city ID column, not via file order.
    """
    records = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) != 3:
                raise DataValidationError(f"line {line_no}: expected 3 columns, got {len(parts)}")
            try:
                cid_f, x, y = (float(p) for p in parts)
            except ValueError as exc:
                raise DataValidationError(f"line {line_no}: non-numeric value") from exc
            if cid_f != int(cid_f):
                raise DataValidationError(f"line {line_no}: city ID must be an integer")
            records.append((int(cid_f), x, y))
    ids = [r[0] for r in records]
    if len(ids) != n or len(set(ids)) != n or set(ids) != set(range(1, n + 1)):
        raise DataValidationError(f"city IDs must be unique and cover exactly 1..{n}")
    coords = np.empty((n, 2), dtype=float)
    for cid, x, y in records:
        coords[cid - 1] = (x, y)
    if not np.all(np.isfinite(coords)):
        raise DataValidationError("coordinates contain NaN or infinity")
    return coords


def file_sha256(path: Path | str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def dataset_hashes() -> dict:
    return {DISTANCE_FILE.name: file_sha256(DISTANCE_FILE), CITY_FILE.name: file_sha256(CITY_FILE)}
