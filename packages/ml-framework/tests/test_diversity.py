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


def test_identical_items_have_a_vendi_score_of_one() -> None:
    """Every Item points the same way, whatever its length: one effective Item."""
    embeddings = np.array([[1.0, 2.0], [2.0, 4.0], [0.5, 1.0], [1.0, 2.0]])

    assert vendi_score(embeddings) == pytest.approx(1.0)


def test_orthogonal_items_have_a_vendi_score_of_their_number() -> None:
    """Three mutually orthogonal Items: three effective Items."""
    assert vendi_score(np.eye(3)) == pytest.approx(3.0)


def test_a_worked_two_item_vendi_score() -> None:
    """Cosine similarity 0.6: K/2 has eigenvalues 0.8 and 0.2.

    exp(-(0.8 ln 0.8 + 0.2 ln 0.2)) = exp(0.178515 + 0.321888) = exp(0.500402)
    = 1.64938.
    """
    embeddings = np.array([[1.0, 0.0], [0.6, 0.8]])

    assert vendi_score(embeddings) == pytest.approx(1.64938, abs=1e-5)
