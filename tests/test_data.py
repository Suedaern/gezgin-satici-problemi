import numpy as np
import pytest

from src.data_loader import (CITY_FILE, DataValidationError, load_coordinates, load_distance_matrix,
                             validate_distance_matrix)


@pytest.fixture(scope="module")
def D():
    return load_distance_matrix()


def test_matrix_dimensions(D):
    assert D.shape == (42, 42)


def test_matrix_symmetric_zero_diagonal_positive(D):
    assert np.array_equal(D, D.T)
    assert np.all(np.diag(D) == 0)
    assert np.all(D[~np.eye(42, dtype=bool)] > 0)
    assert np.all(np.isfinite(D))


def test_known_entries_parsed(D):
    # first row of intercityDistance.txt: 0 8 39 37 50 ...
    assert D[0, 1] == 8 and D[0, 2] == 39 and D[2, 3] == 9


def test_coordinate_mapping_by_id(tmp_path):
    coords = load_coordinates()
    assert coords.shape == (42, 2)
    assert tuple(coords[0]) == (170.0, 85.0)  # city 1
    # reversed file order must give the same ID-based mapping
    lines = [ln.strip() for ln in CITY_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
    shuffled = tmp_path / "city_shuffled.txt"
    shuffled.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")
    assert np.array_equal(load_coordinates(shuffled), coords)


def test_invalid_matrices_rejected():
    good = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=float)
    validate_distance_matrix(good, 3)
    with pytest.raises(DataValidationError):
        validate_distance_matrix(good[:2], None)  # not square
    bad = good.copy(); bad[0, 1] = 5
    with pytest.raises(DataValidationError):
        validate_distance_matrix(bad)  # asymmetric
    bad = good.copy(); bad[1, 1] = 1
    with pytest.raises(DataValidationError):
        validate_distance_matrix(bad)  # nonzero diagonal
    bad = good.copy(); bad[0, 2] = bad[2, 0] = 0
    with pytest.raises(DataValidationError):
        validate_distance_matrix(bad)  # zero off-diagonal
    bad = good.copy(); bad[0, 2] = bad[2, 0] = np.nan
    with pytest.raises(DataValidationError):
        validate_distance_matrix(bad)
    with pytest.raises(DataValidationError):
        validate_distance_matrix(good, 4)  # wrong size


def test_invalid_files_rejected(tmp_path):
    f = tmp_path / "m.txt"
    f.write_text("0 1\n1 x\n", encoding="utf-8")
    with pytest.raises(DataValidationError):
        load_distance_matrix(f, None)
    c = tmp_path / "c.txt"
    c.write_text("1 0 0\n1 1 1\n", encoding="utf-8")  # duplicated ID
    with pytest.raises(DataValidationError):
        load_coordinates(c, 2)
    c.write_text("1 0 0\n2 1\n", encoding="utf-8")  # missing column
    with pytest.raises(DataValidationError):
        load_coordinates(c, 2)
