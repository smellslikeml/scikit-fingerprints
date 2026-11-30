import numpy as np
from scipy.sparse import csr_array
from sklearn.utils._param_validation import validate_params

from skfp.distances.utils import array_to_csr


@validate_params(
    {
        "X": ["array-like", "sparse matrix"],
        "similarity": [str],
    },
    prefer_skip_nested_validation=True,
)
def isim(X: list | np.ndarray | csr_array, similarity: str = "tanimoto") -> float:
    r"""
    Average iSIM similarity for a set of binary fingerprints.

    Computes the iSIM (instant similarity) [1]_ [2]_ aggregate similarity of a
    whole set of N binary fingerprints in :math:`O(N \cdot d)` time, where
    :math:`d` is the number of fingerprint bits. Instead of looping over all
    :math:`N(N-1)/2` fingerprint pairs, iSIM uses per-column sums of the
    fingerprint matrix:

    .. math::

        c_i = \sum_{j=1}^{N} x_{ji}

        a = \sum_{i=1}^{d} \frac{c_i (c_i - 1)}{2}
            \qquad
            d_{off} = \sum_{i=1}^{d} \frac{(N - c_i)(N - c_i - 1)}{2}

        dis = \sum_{i=1}^{d} c_i (N - c_i)
            \qquad
            p = \frac{N(N-1)}{2} \cdot d

    where :math:`a` counts "on bit" coincidences, :math:`d_{off}` counts
    "off bit" coincidences, ``dis`` counts differing bits, and :math:`p` is
    the total number of fingerprint pairs times the number of bits. With
    those sums, the supported variants are:

    .. math::

        sim_{JT} = \frac{a}{a + dis}
        \qquad
        sim_{RR} = \frac{a}{p}
        \qquad
        sim_{SM} = \frac{a + d_{off}}{p}

    Russell-Rao and Sokal-Michener (simple matching) iSIM values are exact
    means of their pairwise counterparts, since their pairwise denominators
    are the constant number of bits. The Tanimoto (Jaccard-Tanimoto, ``JT``)
    variant is an aggregate ratio of sums of intersections and unions, which
    approximates the **median** pairwise Tanimoto similarity of the set,
    rather than being the exact mean of the pairwise values [1]_ [2]_.

    Passing a set of fingerprints in which every bit is zero results in a
    Tanimoto iSIM of 1, following the same convention as the pairwise
    :py:func:`tanimoto_binary_similarity`.

    Parameters
    ----------
    X : {ndarray, CSR sparse array}
        Binary input array with fingerprints in rows, of shape
        :math:`N \times d`.

    similarity : str, default="tanimoto"
        Which aggregate similarity to compute. One of ``"tanimoto"`` (or
        ``"JT"``), ``"russell"`` (or ``"RR"``), and ``"sokal_michener"``
        (or ``"SM"``). Case-insensitive.

    Returns
    -------
    similarity : float
        iSIM aggregate similarity of the whole input set.

    References
    ----------
    .. [1] `Garcia-Piquer A., Gibert J., Adasme-Bahena V., et al.
        "iSIM: instant similarity"
        Digital Discovery, 2024, 3, 1400-1412.
        <https://doi.org/10.1039/d4dd00041b>`_

    .. [2] `iSIM GitHub repository
        <https://github.com/mqcomplab/iSIM>`_

    Examples
    --------
    >>> from skfp.distances import isim
    >>> import numpy as np
    >>> X = np.array([[1, 1, 1, 0], [1, 1, 0, 0], [0, 1, 1, 0]])
    >>> sim = isim(X, similarity="tanimoto")
    >>> float(round(sim, 4))
    0.5556

    >>> from scipy.sparse import csr_array
    >>> X = csr_array([[1, 1, 0], [1, 0, 0], [0, 1, 0]])
    >>> sim = isim(X, similarity="russell")
    >>> float(round(sim, 4))
    0.2222
    """
    similarity = similarity.lower()
    if similarity not in ("tanimoto", "jt", "russell", "rr", "sokal_michener", "sm"):
        raise ValueError(
            f"Unknown similarity: {similarity!r}. "
            f'Allowed options are: "tanimoto" ("JT"), "russell" ("RR"), '
            f'and "sokal_michener" ("SM")'
        )

    X = array_to_csr(X)
    n_features = X.shape[1]
    n_mols = X.shape[0]

    if n_mols < 2:
        # no pairs to compare, the set is trivially self-similar
        return 1.0

    c = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)

    a = np.sum(c * (c - 1) / 2)
    d_off = np.sum((n_mols - c) * (n_mols - c - 1) / 2)
    dis = np.sum(c * (n_mols - c))
    p = n_mols * (n_mols - 1) / 2 * n_features

    if similarity in ("russell", "rr"):
        return float(a / p)
    elif similarity in ("sokal_michener", "sm"):
        return float((a + d_off) / p)
    else:
        # Tanimoto (JT) as an aggregate ratio; conventionally 1 if the set has
        # no "on" bits at all, as there is no dissimilarity to report
        return float(a / (a + dis)) if a + dis != 0 else 1.0
