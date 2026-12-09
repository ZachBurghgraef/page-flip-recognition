"""How much independent, diverse data a set of embeddings holds.

The effective sample size discounts Items that are near-duplicates within
their Group; the Vendi score counts how many distinct Items there effectively
are. Both read one embedding row per Item.
"""

from collections.abc import Sequence

import numpy as np


def effective_sample_size(embeddings: np.ndarray, groups: Sequence[str]) -> float:
    """Return n / (1 + (m - 1) * ICC): how many independent Items these are worth.

    `groups` names each row's Group and m is the mean Group size. ICC is
    `intraclass_correlation(embeddings, groups)`.
    """
    icc = intraclass_correlation(embeddings, groups)
    return effective_sample_size_from_icc(len(embeddings), len(set(groups)), icc)


def effective_sample_size_from_icc(
    item_count: int, group_count: int, icc: float
) -> float:
    """Return n / (1 + (m - 1) * ICC), with m = n / G, for an ICC already known."""
    mean_group_size = item_count / group_count
    return float(item_count / (1 + (mean_group_size - 1) * icc))


def intraclass_correlation(embeddings: np.ndarray, groups: Sequence[str]) -> float:
    """Return ICC(1) of `embeddings` grouped by `groups`, kept in [0, 1].

    The one-way random-effects intraclass correlation. From one-way ANOVA over
    Groups of unequal size n_i: the between-Group variance is (MSB - MSW) / n0,
    with n0 = (n - sum(n_i^2) / n) / (G - 1), and ICC = between / (between +
    MSW). Squared distances are summed over the embedding dimensions. One Item
    per Group gives 0; no variance within any Group gives 1.
    """
    items = np.asarray(embeddings, dtype=float)
    _, group_of_item, sizes = np.unique(
        np.asarray(groups), return_inverse=True, return_counts=True
    )
    item_count, group_count = len(items), len(sizes)
    if group_count < 2:  # noqa: PLR2004 - between-Group variance needs two Groups
        msg = "The intraclass correlation needs at least two Groups"
        raise ValueError(msg)
    if group_count == item_count:
        return 0.0
    means = np.zeros((group_count, items.shape[1]))
    np.add.at(means, group_of_item, items)
    means /= sizes[:, None]
    between_squares = float(
        (sizes * ((means - items.mean(axis=0)) ** 2).sum(axis=1)).sum()
    )
    within_squares = float(((items - means[group_of_item]) ** 2).sum())
    between_mean_square = between_squares / (group_count - 1)
    within_mean_square = within_squares / (item_count - group_count)
    n0 = (item_count - float((sizes**2).sum()) / item_count) / (group_count - 1)
    between = max((between_mean_square - within_mean_square) / n0, 0.0)
    if between + within_mean_square == 0:
        return 1.0
    return between / (between + within_mean_square)


def vendi_score(embeddings: np.ndarray) -> float:
    """Return the Vendi score: the effective number of distinct Items.

    The exponential of the Shannon entropy of the eigenvalues of K / n, where K
    is the cosine-similarity matrix of the mean-centred embeddings. Centring
    first keeps features that are all non-negative (such as a ResNet's) from
    making every pair look alike and squashing the score. It is 1 when there
    is no spread, or all spread is along one line; centring costs one
    dimension, so n orthogonal directions count as n - 1. The eigenvalues are
    taken from the d x d matrix X^T X / n, which shares K / n's non-zero ones.
    """
    items = np.asarray(embeddings, dtype=float)
    centred = items - items.mean(axis=0)
    lengths = np.linalg.norm(centred, axis=1, keepdims=True)
    if np.all(lengths == 0):
        return 1.0
    if np.any(lengths == 0):
        msg = "An embedding at the mean has no direction once centred"
        raise ValueError(msg)
    unit_items = centred / lengths
    eigenvalues = np.linalg.eigvalsh(unit_items.T @ unit_items / len(items))
    eigenvalues = eigenvalues[eigenvalues > 0]
    return float(np.exp(-(eigenvalues * np.log(eigenvalues)).sum()))
