import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_array

from skfp.distances import (
    isim,
    russell_binary_similarity,
    tanimoto_binary_similarity,
)


def _brute_force_mean_pairwise(X: np.ndarray, metric: str) -> float:
    n_mols, n_features = X.shape
    pair_vals = [
        (
            np.logical_and(X[i], X[j]).sum() / n_features
            if metric == "russell"
            else (np.logical_and(X[i], X[j]) + np.logical_not(X[i] | X[j])).sum()
            / n_features
        )
        for i in range(n_mols)
        for j in range(i + 1, n_mols)
    ]
    return float(np.mean(pair_vals))


def _brute_force_tanimoto_aggregate_ratio(X: np.ndarray) -> float:
    # ratio of summed pairwise intersections and unions, i.e. a / (a + dis)
    n_mols = X.shape[0]
    intersections = [
        np.logical_and(X[i], X[j]).sum()
        for i in range(n_mols)
        for j in range(i + 1, n_mols)
    ]
    unions = [
        np.logical_or(X[i], X[j]).sum()
        for i in range(n_mols)
        for j in range(i + 1, n_mols)
    ]
    total_intersection = sum(intersections)
    total_union = sum(unions)
    return total_intersection / total_union if total_union != 0 else 1.0


def _reference_calculate_isim(X: np.ndarray, similarity: str) -> float:
    # closed forms from the iSIM reference implementation (mqcomplab/iSIM),
    # re-derived independently as an equivalence check
    c = X.sum(axis=0).astype(np.float64)
    N, d = X.shape

    a = np.sum(c * (c - 1) / 2)
    d_off = np.sum((N - c) * (N - c - 1) / 2)
    dis = np.sum(c * (N - c))
    p = N * (N - 1) / 2 * d

    if similarity == "RR":
        return a / p
    elif similarity == "SM":
        return (a + d_off) / p
    else:
        return a / (a + dis) if a + dis != 0 else 1.0


def test_isim_russell_and_sokal_michener_are_exact_mean_pairwise():
    rng = np.random.default_rng(0)
    X = rng.integers(0, 2, size=(8, 16))

    assert_allclose(
        isim(X, similarity="russell"),
        _brute_force_mean_pairwise(X, "russell"),
    )
    assert_allclose(
        isim(X, similarity="sokal_michener"),
        _brute_force_mean_pairwise(X, "sokal_michener"),
    )


def test_isim_tanimoto_is_aggregate_ratio_not_mean_of_ratios():
    rng = np.random.default_rng(1)
    X = rng.integers(0, 2, size=(8, 16))

    # equal to the ratio-of-sums closed form...
    assert_allclose(
        isim(X, similarity="tanimoto"),
        _brute_force_tanimoto_aggregate_ratio(X),
    )

    # ...and NOT equal to the mean of pairwise Tanimoto values
    mean_pairwise = np.mean(
        [
            tanimoto_binary_similarity(X[i], X[j])
            for i in range(len(X))
            for j in range(i + 1, len(X))
        ]
    )
    assert not np.isclose(isim(X, similarity="tanimoto"), mean_pairwise)


@pytest.mark.parametrize(
    "similarity, abbreviation",
    [("tanimoto", "JT"), ("russell", "RR"), ("sokal_michener", "SM")],
)
def test_isim_reference_equivalence(similarity, abbreviation):
    rng = np.random.default_rng(2)
    for _ in range(5):
        X = rng.integers(0, 2, size=(rng.integers(2, 12), rng.integers(4, 32)))
        assert_allclose(
            isim(X, similarity=similarity),
            _reference_calculate_isim(X, abbreviation),
        )


def test_isim_dense_and_sparse_equal():
    rng = np.random.default_rng(3)
    X = rng.integers(0, 2, size=(10, 20))
    X_sparse = csr_array(X)

    for similarity in ["tanimoto", "russell", "sokal_michener"]:
        assert_allclose(
            isim(X, similarity=similarity),
            isim(X_sparse, similarity=similarity),
        )


def test_isim_two_molecules_reduces_to_pairwise_index():
    X = np.array([[1, 1, 0, 0], [1, 0, 1, 0]])

    assert_allclose(
        isim(X, similarity="tanimoto"),
        tanimoto_binary_similarity(X[0], X[1]),
    )
    assert_allclose(
        isim(X, similarity="russell"),
        russell_binary_similarity(X[0], X[1]),
    )


def test_isim_all_zero_set():
    X = np.zeros((5, 8), dtype=np.uint8)

    assert_allclose(isim(X, similarity="tanimoto"), 1.0)
    assert_allclose(isim(X, similarity="russell"), 0.0)
    assert_allclose(isim(X, similarity="sokal_michener"), 1.0)


def test_isim_single_sample():
    X = np.array([[1, 0, 1, 1]])

    assert_allclose(isim(X, similarity="tanimoto"), 1.0)
    assert_allclose(isim(X, similarity="russell"), 1.0)
    assert_allclose(isim(X, similarity="sokal_michener"), 1.0)


def test_isim_single_column():
    X = np.array([[1], [1], [0]])

    assert_allclose(isim(X, similarity="russell"), 1 / 3)
    assert_allclose(isim(X, similarity="sokal_michener"), 1 / 3)
    assert_allclose(isim(X, similarity="tanimoto"), 1 / 3)


def test_isim_invalid_similarity():
    X = np.array([[1, 0], [0, 1]])

    with pytest.raises(ValueError, match="Unknown similarity"):
        isim(X, similarity="dice")


def test_isim_doctest_examples():
    import doctest
    from importlib import import_module

    isim_module = import_module("skfp.distances.isim")

    assert doctest.testmod(isim_module).failed == 0
