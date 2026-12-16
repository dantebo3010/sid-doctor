"""Residual k-means (RK-Means) semantic ID tokenizer."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .data import Dataset


@dataclass(frozen=True)
class TokenizationResult:
    """Output of residual k-means semantic ID tokenization."""

    item_ids: list[str]
    base_codes: list[tuple[int, ...]]
    full_codes: list[tuple[int, ...]]
    codebooks: list[list[list[float]]]
    level_mse: list[float]
    initial_mse: float
    levels: int
    codebook_size: int
    source: str
    balanced: bool = False
    tokenizer: str = "rkmeans"

    @property
    def n_items(self) -> int:
        return len(self.base_codes)


def _sq_dist(a: list[float], b: list[float]) -> float:
    total = 0.0
    for x, y in zip(a, b):
        d = x - y
        total += d * d
    return total


def _mean_sq_norm(vectors: list[list[float]]) -> float:
    if not vectors:
        return 0.0
    total = 0.0
    for vec in vectors:
        for val in vec:
            total += val * val
    return total / len(vectors)


def _kmeans_pp_init(
    vectors: list[list[float]], k: int, rng: random.Random
) -> list[list[float]]:
    """Seeded k-means++-style initialization."""
    n = len(vectors)
    centroids: list[list[float]] = [list(vectors[rng.randrange(n)])]
    min_dists = [_sq_dist(v, centroids[0]) for v in vectors]

    for _ in range(1, k):
        total_dist = sum(min_dists)
        if total_dist <= 0.0:
            # All points coincide with existing centroids; pick uniformly.
            chosen = list(vectors[rng.randrange(n)])
        else:
            threshold = rng.random() * total_dist
            cumulative = 0.0
            chosen_idx = n - 1
            for idx, d in enumerate(min_dists):
                cumulative += d
                if cumulative >= threshold:
                    chosen_idx = idx
                    break
            chosen = list(vectors[chosen_idx])
        centroids.append(chosen)

        for idx, vec in enumerate(vectors):
            d = _sq_dist(vec, chosen)
            if d < min_dists[idx]:
                min_dists[idx] = d

    return centroids


def _assign_balanced(
    residuals: list[list[float]],
    centroids: list[list[float]],
    k: int,
) -> list[int]:
    """Greedy capacity-constrained assignment capping each cluster at ceil(n / k).

    Scores all n * k (item, centroid) pairs by squared Euclidean distance, sorts
    by (sq_dist, item_index, centroid_index) for deterministic tie-breaking, and
    greedily assigns each unassigned item to the closest centroid with remaining
    capacity. Total capacity k * ceil(n / k) >= n guarantees every item is
    assigned. This is a greedy heuristic, not optimal transport / Sinkhorn.

    Per-call complexity: O(n * k * (d + log(n * k))) time, O(n * k) extra space.
    """
    n = len(residuals)
    cap = (n + k - 1) // k
    pairs: list[tuple[float, int, int]] = []
    for i, vec in enumerate(residuals):
        for c_idx in range(k):
            pairs.append((_sq_dist(vec, centroids[c_idx]), i, c_idx))
    pairs.sort()

    assignments = [-1] * n
    counts = [0] * k
    assigned = 0
    for _, i, c_idx in pairs:
        if assignments[i] == -1 and counts[c_idx] < cap:
            assignments[i] = c_idx
            counts[c_idx] += 1
            assigned += 1
            if assigned == n:
                break

    return assignments


def _fit_kmeans_level(
    residuals: list[list[float]],
    k: int,
    max_iter: int,
    rng: random.Random,
    balanced: bool = False,
) -> tuple[list[int], list[list[float]]]:
    """Run Lloyd's k-means on residual vectors for a single quantization level."""
    dim = len(residuals[0])
    centroids = _kmeans_pp_init(residuals, k, rng)
    assignments = [-1] * len(residuals)

    for _ in range(max_iter):
        if balanced:
            new_assignments = _assign_balanced(residuals, centroids, k)
            changed = new_assignments != assignments
            assignments = new_assignments
        else:
            changed = False
            for i, vec in enumerate(residuals):
                best_c = 0
                best_d = _sq_dist(vec, centroids[0])
                for c_idx in range(1, k):
                    d = _sq_dist(vec, centroids[c_idx])
                    if d < best_d:
                        best_d = d
                        best_c = c_idx
                if assignments[i] != best_c:
                    assignments[i] = best_c
                    changed = True

        if not changed:
            break

        # Update centroids; empty clusters keep their previous centroid (dead code).
        sums = [[0.0] * dim for _ in range(k)]
        counts = [0] * k
        for vec, c_idx in zip(residuals, assignments):
            counts[c_idx] += 1
            acc = sums[c_idx]
            for d in range(dim):
                acc[d] += vec[d]

        for c_idx in range(k):
            count = counts[c_idx]
            if count > 0:
                inv = 1.0 / count
                centroids[c_idx] = [val * inv for val in sums[c_idx]]

    return assignments, centroids


def _append_collision_suffix(
    base_codes: list[tuple[int, ...]],
) -> list[tuple[int, ...]]:
    """Append deterministic collision suffix token (0, 1, 2, ...) to guarantee uniqueness."""
    seen_counts: dict[tuple[int, ...], int] = {}
    full_codes: list[tuple[int, ...]] = []
    for code in base_codes:
        suffix = seen_counts.get(code, 0)
        seen_counts[code] = suffix + 1
        full_codes.append((*code, suffix))
    return full_codes


def subspace_slices(dim: int, subspaces: int) -> list[tuple[int, int]]:
    """Deterministically partition `dim` dimensions into `subspaces` contiguous slices.

    When `dim` is not evenly divisible by `subspaces`, the first `dim % subspaces`
    subspaces receive `dim // subspaces + 1` dimensions and the rest receive
    `dim // subspaces` (e.g., dim=64, subspaces=3 -> [(0, 22), (22, 43), (43, 64)]).
    """
    if subspaces < 1:
        raise ValueError(f"subspaces must be >= 1, got {subspaces}.")
    if dim < subspaces:
        raise ValueError(f"dim ({dim}) must be >= subspaces ({subspaces}).")

    base, rem = divmod(dim, subspaces)
    slices: list[tuple[int, int]] = []
    start = 0
    for idx in range(subspaces):
        width = base + (1 if idx < rem else 0)
        slices.append((start, start + width))
        start += width
    return slices


class RKMeansTokenizer:
    """Coarse-to-fine Residual K-Means (RK-Means) Semantic ID tokenizer.

    At each level l in 0..levels-1, quantizes current residuals into codebook_size
    centroids and subtracts the assigned centroid to form residuals for level l+1.
    Appends a deterministic collision-disambiguation suffix token so every item
    receives a unique full semantic ID.
    """

    def __init__(
        self,
        levels: int = 3,
        codebook_size: int = 12,
        max_iter: int = 20,
        seed: int = 42,
        balanced: bool = False,
    ) -> None:
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}.")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

        self.levels = levels
        self.codebook_size = codebook_size
        self.max_iter = max_iter
        self.seed = seed
        self.balanced = bool(balanced)

    def fit_transform(self, dataset: Dataset) -> TokenizationResult:
        """Fit residual codebooks on dataset and return base + disambiguated SIDs."""
        rng = random.Random(self.seed)
        residuals = [list(vec) for vec in dataset.vectors]
        dim = dataset.dim
        initial_mse = _mean_sq_norm(residuals)

        per_item_tokens: list[list[int]] = [[] for _ in range(dataset.n_items)]
        codebooks: list[list[list[float]]] = []
        level_mse: list[float] = []

        for _ in range(self.levels):
            assignments, centroids = _fit_kmeans_level(
                residuals=residuals,
                k=self.codebook_size,
                max_iter=self.max_iter,
                rng=rng,
                balanced=self.balanced,
            )
            codebooks.append(centroids)

            for i, c_idx in enumerate(assignments):
                per_item_tokens[i].append(c_idx)
                centroid = centroids[c_idx]
                res = residuals[i]
                for d in range(dim):
                    res[d] -= centroid[d]

            level_mse.append(_mean_sq_norm(residuals))

        base_codes = [tuple(tokens) for tokens in per_item_tokens]
        full_codes = _append_collision_suffix(base_codes)

        return TokenizationResult(
            item_ids=list(dataset.item_ids),
            base_codes=base_codes,
            full_codes=full_codes,
            codebooks=codebooks,
            level_mse=level_mse,
            initial_mse=initial_mse,
            levels=self.levels,
            codebook_size=self.codebook_size,
            source=dataset.source,
            balanced=self.balanced,
            tokenizer="rkmeans",
        )


class ProductQuantizationTokenizer:
    """Product Quantization (PQ) semantic ID tokenizer with matched L subspaces and K codes.

    Partitions the input dimensions into `levels` deterministic contiguous subspaces
    via `subspace_slices(dim, levels)` and runs Lloyd's k-means independently on
    each subspace. Appends a deterministic collision-disambiguation suffix token.
    """

    def __init__(
        self,
        levels: int = 3,
        codebook_size: int = 12,
        max_iter: int = 20,
        seed: int = 42,
    ) -> None:
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}.")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}.")

        self.levels = levels
        self.codebook_size = codebook_size
        self.max_iter = max_iter
        self.seed = seed

    def fit_transform(self, dataset: Dataset) -> TokenizationResult:
        """Fit independent subspace codebooks and return base + disambiguated SIDs."""
        slices = subspace_slices(dataset.dim, self.levels)
        rng = random.Random(self.seed)
        residuals = [list(vec) for vec in dataset.vectors]
        initial_mse = _mean_sq_norm(residuals)

        per_item_tokens: list[list[int]] = [[] for _ in range(dataset.n_items)]
        codebooks: list[list[list[float]]] = []
        level_mse: list[float] = []

        for start, end in slices:
            sub_vectors = [vec[start:end] for vec in dataset.vectors]
            assignments, centroids = _fit_kmeans_level(
                residuals=sub_vectors,
                k=self.codebook_size,
                max_iter=self.max_iter,
                rng=rng,
            )
            codebooks.append(centroids)

            for i, c_idx in enumerate(assignments):
                per_item_tokens[i].append(c_idx)
                centroid = centroids[c_idx]
                res = residuals[i]
                for offset, val in enumerate(centroid):
                    res[start + offset] -= val

            level_mse.append(_mean_sq_norm(residuals))

        base_codes = [tuple(tokens) for tokens in per_item_tokens]
        full_codes = _append_collision_suffix(base_codes)

        return TokenizationResult(
            item_ids=list(dataset.item_ids),
            base_codes=base_codes,
            full_codes=full_codes,
            codebooks=codebooks,
            level_mse=level_mse,
            initial_mse=initial_mse,
            levels=self.levels,
            codebook_size=self.codebook_size,
            source=dataset.source,
            tokenizer="pq",
        )


class RandomCodeTokenizer:
    """Uniform random semantic ID baseline with matched L levels and K codebook size.

    Assigns each item `levels` i.i.d. uniform tokens in `0..codebook_size-1`.
    Reconstruction MSE is undefined (level_mse is empty).
    """

    def __init__(
        self,
        levels: int = 3,
        codebook_size: int = 12,
        seed: int = 42,
    ) -> None:
        if levels < 1:
            raise ValueError(f"levels must be >= 1, got {levels}.")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}.")

        self.levels = levels
        self.codebook_size = codebook_size
        self.seed = seed

    def fit_transform(self, dataset: Dataset) -> TokenizationResult:
        """Sample uniform random base codes and append collision suffixes."""
        rng = random.Random(self.seed)
        base_codes = [
            tuple(rng.randrange(self.codebook_size) for _ in range(self.levels))
            for _ in range(dataset.n_items)
        ]
        full_codes = _append_collision_suffix(base_codes)

        return TokenizationResult(
            item_ids=list(dataset.item_ids),
            base_codes=base_codes,
            full_codes=full_codes,
            codebooks=[],
            level_mse=[],
            initial_mse=0.0,
            levels=self.levels,
            codebook_size=self.codebook_size,
            source=dataset.source,
            tokenizer="random",
        )
