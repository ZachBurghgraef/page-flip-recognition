"""Effective sample size and the Vendi score, on cases worked out by hand (#5)."""

import numpy as np
import pytest

from ml_framework.diversity import effective_sample_size, vendi_score


def test_identical_items_within_each_group_count_as_one_example_per_group() -> None:
    """ICC is 1, so n / (1 + (m - 1)) = n / m = the number of Groups: 3."""
    centres = {"g": [1.0, 0.0], "h": [0.0, 1.0], "k": [1.0, 1.0]}
    groups = [group for group in centres for _ in range(4)]
    embeddings = np.array([centres[group] for group in groups])

    assert effective_sample_size(embeddings, groups) == pytest.approx(3.0)


def test_items_that_are_each_their_own_group_count_fully() -> None:
    """With one Item per Group, m = 1, so the effective size is n: 5."""
    embeddings = np.random.default_rng(0).normal(size=(5, 3))

    assert effective_sample_size(embeddings, ["a", "b", "c", "d", "e"]) == (
        pytest.approx(5.0)
    )


def test_a_worked_one_dimensional_example() -> None:
    """Groups g = {0, 2} and h = {4, 6}.

    Group means 1 and 5, grand mean 3. Between: 2*4 + 2*4 = 16 over 1 degree
    of freedom, MSB = 16. Within: 1+1+1+1 = 4 over 2, MSW = 2. n0 = 2, so the
    between-Group variance is (16 - 2) / 2 = 7 and ICC = 7 / (7 + 2) = 7/9.
    m = 2, so the effective size is 4 / (1 + 7/9) = 2.25.
    """
    embeddings = np.array([[0.0], [2.0], [4.0], [6.0]])

    assert effective_sample_size(embeddings, ["g", "g", "h", "h"]) == (
        pytest.approx(2.25)
    )


def test_dimensions_pool_their_variances() -> None:
    """A second, constant dimension adds no variance, so the answer stays 2.25."""
    embeddings = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0], [6.0, 5.0]])

    assert effective_sample_size(embeddings, ["g", "g", "h", "h"]) == (
        pytest.approx(2.25)
    )


def test_a_negative_icc_estimate_is_taken_as_zero() -> None:
    """Groups g = {0, 2} and h = {2, 0} have equal means.

    MSB = 0, MSW = 2, so the between-Group estimate is (0 - 2) / 2 = -1. ICC is
    floored at 0, so the effective size is n: 4.
    """
    embeddings = np.array([[0.0], [2.0], [2.0], [0.0]])

    assert effective_sample_size(embeddings, ["g", "g", "h", "h"]) == (
        pytest.approx(4.0)
    )


# The Vendi score is taken on mean-centred embeddings: subtract the mean, then
# L2-normalise, then the cosine kernel. Non-negative features (such as a ResNet's)
# otherwise make every pair look alike and squash the score.


def test_identical_items_have_a_vendi_score_of_one() -> None:
    """No spread at all: one effective Item."""
    assert vendi_score(np.ones((4, 3))) == pytest.approx(1.0)


def test_items_along_one_line_have_a_vendi_score_of_one() -> None:
    """Centred, they point one way or its opposite: the kernel has rank one."""
    embeddings = np.array([[1.0, 2.0], [2.0, 4.0], [0.5, 1.0], [1.0, 2.0]])

    assert vendi_score(embeddings) == pytest.approx(1.0)


def test_a_worked_centred_vendi_score() -> None:
    """e1, -e1, e2, -e2 are already centred.

    Cosines: 1 with itself, -1 with its opposite, 0 across axes. K has
    eigenvalues 2, 2, 0, 0, so K / 4 has 1/2 and 1/2: exp(ln 2) = 2.
    """
    embeddings = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]])

    assert vendi_score(embeddings) == pytest.approx(2.0)


def test_centring_undoes_a_shared_positive_offset() -> None:
    """Three clusters e_i + (1, 1, 1), two Items each.

    Uncentred, every cross-cluster cosine is 5/6, and K / 6 has eigenvalues
    8/9, 1/18, 1/18: a score of exp(0.42584) = 1.53. Centred, the clusters sit
    at e_i - (1/3, 1/3, 1/3), 120 degrees apart (cosine -1/2), so K has
    eigenvalues 3, 3 (and zeros) over n = 6: 1/2 and 1/2, a score of 2.
    Centring costs one dimension: three orthogonal directions count as two.
    """
    offset_clusters = np.eye(3) + 1.0
    embeddings = np.repeat(offset_clusters, 2, axis=0)

    assert vendi_score(embeddings) == pytest.approx(2.0)


def test_an_item_at_the_mean_is_refused() -> None:
    """Centred, it is all zeros and has no direction."""
    embeddings = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])

    with pytest.raises(ValueError, match="mean"):
        vendi_score(embeddings)
