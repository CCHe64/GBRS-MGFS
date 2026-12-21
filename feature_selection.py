"""Grouped, multi-granularity feature selection for tabular feature matrices."""

from numbers import Integral
import warnings

import numpy as np
from numba import njit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_selection import f_classif
from sklearn.preprocessing import MinMaxScaler
from sklearn.utils.validation import check_is_fitted

__all__ = ["GranularFeatureSelector"]


def _as_features(X):
    X = np.asarray(X)
    if X.dtype not in (np.dtype("float16"), np.dtype("float32"), np.dtype("float64")):
        X = X.astype(np.float64)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X must have shape (n_samples, n_features) with nonzero axes.")
    missing = np.isnan(X)
    if missing.any():
        X = X.copy()
        X[missing] = 0.0
    return X


def _f_scores(X, y):
    # Constant columns naturally produce NaNs in the ANOVA F statistic.
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.filterwarnings(
            "ignore", message=r"(?s)^Features .* are constant\.$", category=UserWarning
        )
        scores = f_classif(X, y)[0]
    scores[np.isnan(scores)] = 0.0
    return scores


def _prefilter(X, y, ratio):
    """Select the F-score prefix using the original prefix-index convention."""
    scores = _f_scores(X, y)
    invalid = ~np.isfinite(scores) | (scores < 0.0) | (scores > 100_000.0)
    scores[invalid] = 0.0
    minimum, maximum = scores.min(), scores.max()
    if maximum == minimum:
        return np.empty(0, dtype=np.intp)

    scores = (scores - minimum) / (maximum - minimum)
    ordered_scores = np.sort(scores)[::-1]
    total = np.sum(ordered_scores)
    prefix = np.cumsum(ordered_scores, dtype=np.float64)
    area_ratios = (prefix / total).astype(scores.dtype)
    error = np.abs(area_ratios - ratio)
    closest = int(np.argmin(error))

    # Prefix sums can round differently from the original separate reductions.
    # Recheck near-ties in the original order and with its np.sum expression.
    cumulative_error = scores.size * np.finfo(np.float64).eps
    pairwise_error = (16 + np.ceil(np.log2(scores.size))) * np.finfo(scores.dtype).eps
    tolerance = 4.0 * (cumulative_error + pairwise_error)
    near_best = np.flatnonzero(error <= error[closest] + tolerance)
    if near_best.size > 1:
        original_prefix = np.array(
            [np.sum(ordered_scores[: index + 1]) for index in near_best],
            dtype=scores.dtype,
        )
        original_errors = np.abs(original_prefix / total - ratio)
        closest = int(near_best[np.argmin(original_errors)])

    # The reference evaluates prefix i + 1 but retains the first i columns.
    return np.argsort(scores)[::-1][:closest]


def _feature_groups(X, y, group_size, block_size=32):
    """Group columns using only the Pearson rows for the chosen group anchors."""
    if X.shape[1] == 1:
        return (np.array([0], dtype=np.intp),)

    scores = _f_scores(X, y)
    n_groups = (X.shape[1] + group_size - 1) // group_size
    anchors = np.argsort(scores)[::-1][:n_groups][::-1]
    candidates = np.arange(X.shape[1])
    groups = []

    # Follow the centering, normalization and clipping of np.corrcoef.
    centered = np.array(X, dtype=np.float64).T
    centered -= centered.mean(axis=1, keepdims=True)
    factor = 1.0 / (X.shape[0] - 1)
    std = np.sqrt(np.einsum("ij,ij->i", centered, centered) * factor)

    for start in range(0, n_groups, block_size):
        block = anchors[start : start + block_size]
        correlations = centered[block] @ centered.T
        correlations *= factor
        with np.errstate(divide="ignore", invalid="ignore"):
            correlations /= std[block, None]
            correlations /= std[None, :]
        np.clip(correlations, -1.0, 1.0, out=correlations)
        rows = np.abs(correlations.astype(np.float16))
        rows[:, anchors] = -10.0
        rows[np.arange(block.size), block] = 1.0

        for row in rows:
            nearest = candidates[np.argsort(row[candidates])[::-1][:group_size]]
            groups.append(nearest)
            # Retain the reference candidate order for score ties.
            candidates = np.array(
                list(set(candidates) - set(nearest)), dtype=np.intp
            )
    return tuple(groups)


def _sample_buckets(y, n_groups, sample_limit, seed):
    """Use the reference round-robin class counts and group-specific seeds."""
    if len(y) <= sample_limit:
        return tuple(np.arange(len(y)) for _ in range(n_groups))

    class_indices = [np.flatnonzero(y == label) for label in range(y.max() + 1)]
    capacities = np.array([group.size for group in class_indices])
    take = np.zeros_like(capacities)
    remaining = sample_limit
    while remaining:
        for label in range(len(class_indices)):
            if take[label] < capacities[label]:
                take[label] += 1
                remaining -= 1
                if remaining == 0:
                    break

    buckets = []
    for group_id in range(n_groups):
        rng = np.random.RandomState(seed + group_id)
        buckets.append(
            np.concatenate([
                rng.choice(indices, count, replace=False)
                for indices, count in zip(class_indices, take)
            ])
        )
    return tuple(buckets)


@njit(cache=True)
def _tree_statistics(children, y):
    """Accumulate subtree sizes and pure labels in linkage merge order."""
    n_leaves = y.size
    n_nodes = n_leaves + children.shape[0]
    sizes = np.ones(n_nodes, dtype=np.int64)
    pure = np.full(n_nodes, -1, dtype=np.int64)
    pure[:n_leaves] = y

    for i in range(children.shape[0]):
        left, right = children[i]
        parent = n_leaves + i
        sizes[parent] = sizes[left] + sizes[right]
        if pure[left] == pure[right]:
            pure[parent] = pure[left]

    return sizes, pure


@njit(cache=True)
def _positive_region(children, n_leaves, sizes, pure, max_samples, n_classes):
    """Count class memberships in pure, nonsingleton clusters of the tree cut."""
    positive = np.zeros(n_classes, dtype=np.int64)
    stack = np.empty(sizes.size, dtype=np.int64)
    stack[0] = sizes.size - 1
    pending = 1

    while pending:
        pending -= 1
        node = stack[pending]
        size = sizes[node]
        if size <= max_samples:
            if size > 1 and pure[node] >= 0:
                positive[pure[node]] += size
        else:
            left, right = children[node - n_leaves]
            stack[pending] = left
            stack[pending + 1] = right
            pending += 2

    return positive


def _reduce_group(X, y, cluster_limits, score_id):
    """Run each forward search, reusing a tree for identical candidate columns."""
    first = int(np.argmax(_f_scores(X, y)))
    candidates = [index for index in range(X.shape[1]) if index != first]
    _, labels = np.unique(y, return_inverse=True)
    class_sizes = np.bincount(labels)
    tree_cache = {}
    selections = []

    for max_samples in cluster_limits:
        selected = [first]
        remaining = candidates.copy()
        best_score = -1.0
        while remaining:
            scores = np.empty(len(remaining))
            for index, candidate in enumerate(remaining):
                columns = (*selected, candidate)
                if columns not in tree_cache:
                    estimator = AgglomerativeClustering(
                        n_clusters=None, distance_threshold=0, linkage="single"
                    )
                    estimator.fit(X[:, columns])
                    children = estimator.children_
                    sizes, pure = _tree_statistics(children, labels)
                    tree_cache[columns] = children, sizes, pure

                children, sizes, pure = tree_cache[columns]
                positive = _positive_region(
                    children, len(y), sizes, pure, max_samples, class_sizes.size
                )
                if score_id == 0:
                    scores[index] = positive.sum()
                elif score_id == 1:
                    scores[index] = np.round(positive.sum() / len(y), 8)
                else:
                    scores[index] = np.round(np.mean(positive / class_sizes), 8)

            winner = int(np.argmax(scores))
            if scores[winner] < best_score:
                break
            best_score = scores[winner]
            selected.append(remaining.pop(winner))

        selections.append(np.array(selected, dtype=np.intp))
    return selections


class GranularFeatureSelector(TransformerMixin, BaseEstimator):
    """Select features by F-score filtering, grouping and granular reduction.

    Parameters
    ----------
    prefilter_ratio : float, default=0.98
        Target cumulative fraction of the normalized F scores.
    group_size : int, default=5
        Maximum number of columns per correlation group.
    sample_limit : int, default=100
        Maximum number of training cases used per group.
    max_samples : tuple of int, default=(2, 5, 8)
        Maximum cluster sizes. Each value produces one feature view.
    score_id : int, default=1
        Use positive-region counts (0), their global proportion (1), or
        the mean of classwise proportions (2).
    random_state : int, default=0
        Seed for the class-balanced group subsamples.

    Attributes
    ----------
    scaler_ : MinMaxScaler
        Column scaling fitted on all training cases.
    prefilter_indices_ : ndarray
        Original input indices of the screened feature matrix.
    group_indices_, sample_indices_ : tuple of ndarray
        Screened column indices and training row indices for each group.
    view_indices_ : tuple of ndarray
        Selected indices for each view, relative to the screened matrix.
    selected_indices_ : tuple of ndarray
        Selected indices for each view, relative to the original matrix.
        The order matches transform_views.
    """

    def __init__(
        self,
        prefilter_ratio=0.98,
        group_size=5,
        sample_limit=100,
        max_samples=(2, 5, 8),
        score_id=1,
        random_state=0,
    ):
        self.prefilter_ratio = prefilter_ratio
        self.group_size = group_size
        self.sample_limit = sample_limit
        self.max_samples = max_samples
        self.score_id = score_id
        self.random_state = random_state

    def fit(self, X, y):
        """Learn the scaler, group subsamples and selected columns from X and y."""
        X = _as_features(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.size != X.shape[0] or y.size < 2:
            raise ValueError("Provide one label per case and at least two cases.")
        if not isinstance(self.group_size, Integral) or self.group_size < 1:
            raise ValueError("group_size must be a positive integer.")
        if not isinstance(self.sample_limit, Integral) or self.sample_limit < 2:
            raise ValueError("sample_limit must be an integer >= 2.")
        if self.score_id not in (0, 1, 2):
            raise ValueError("score_id must be 0, 1 or 2.")
        limits = (
            (self.max_samples,) if isinstance(self.max_samples, Integral)
            else tuple(self.max_samples)
        )
        if not limits or any(limit < 1 for limit in limits):
            raise ValueError("Provide at least one positive maximum cluster size.")

        _, labels = np.unique(y, return_inverse=True)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(X)
        prefilter_indices = _prefilter(scaled, labels, self.prefilter_ratio)
        if prefilter_indices.size == 0:
            raise ValueError("The original F-score prefilter retained zero columns.")
        screened = scaled[:, prefilter_indices]
        del scaled

        groups = _feature_groups(screened, labels, self.group_size)
        buckets = _sample_buckets(labels, len(groups), self.sample_limit, self.random_state)
        selections = [[] for _ in limits]
        for columns, rows in zip(groups, buckets):
            # Column-first storage retains the columnwise F-score reduction order.
            local_X = np.asfortranarray(screened[np.ix_(rows, columns)])
            for out, local_indices in zip(
                selections, _reduce_group(local_X, labels[rows], limits, self.score_id)
            ):
                out.append(columns[local_indices])

        self.n_features_in_ = X.shape[1]
        self.max_samples_ = limits
        self.scaler_ = scaler
        self.prefilter_indices_ = prefilter_indices
        self.group_indices_ = groups
        self.sample_indices_ = buckets
        self.view_indices_ = tuple(np.unique(np.concatenate(view)) for view in selections)
        self.selected_indices_ = tuple(prefilter_indices[view] for view in self.view_indices_)
        return self

    def transform_prefilter(self, X):
        """Scale and select the columns shared by all views."""
        check_is_fitted(self, "selected_indices_")
        X = _as_features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} input columns.")
        indices = self.prefilter_indices_
        screened = X[:, indices]
        screened *= self.scaler_.scale_[indices]
        screened += self.scaler_.min_[indices]
        return screened

    def transform(self, X):
        """Return the reduced matrix for the first maximum cluster size."""
        screened = self.transform_prefilter(X)
        return screened[:, self.view_indices_[0]]

    def transform_views(self, X):
        """Return the reduced matrices for all maximum cluster sizes."""
        screened = self.transform_prefilter(X)
        return tuple(screened[:, indices] for indices in self.view_indices_)
