"""Residual k-means (RK-Means) semantic ID tokenizer."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .data import Dataset

# Safe Euclidean norm range where math.dist(a, b)**2 neither underflows to
# subnormal/zero nor overflows IEEE-754 float64. Outside this range (including
# 0.0, subnormals, huge values, inf, or NaN), helpers fall back to exact _sq_dist.
_MIN_SAFE_DIST = 1e-150
_MAX_SAFE_DIST = 1e150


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
    dim = len(vectors[0])
    mdist = math.dist
    sq_margin = 1.0 + max(1e-9, dim * 1e-12)

    c0 = list(vectors[rng.randrange(n)])
    centroids: list[list[float]] = [c0]
    min_dists = [_sq_dist(v, c0) for v in vectors]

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
            cur = min_dists[idx]
            if cur <= 0.0:
                continue
            md = mdist(vec, chosen)
            if _MIN_SAFE_DIST <= md <= _MAX_SAFE_DIST and md * md > cur * sq_margin:
                continue
            d = _sq_dist(vec, chosen)
            if d < cur:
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
    dim = len(residuals[0])
    cap = (n + k - 1) // k
    mdist = math.dist
    isfinite = math.isfinite
    margin = 1.0 + max(1e-9, dim * 1e-12)

    pairs: list[tuple[float, int, int]] = []
    use_exact_fallback = False
    for i, vec in enumerate(residuals):
        for c_idx in range(k):
            md = mdist(vec, centroids[c_idx])
            if not isfinite(md) or (md != 0.0 and (md < _MIN_SAFE_DIST or md > _MAX_SAFE_DIST)):
                use_exact_fallback = True
                break
            pairs.append((md, i, c_idx))
        if use_exact_fallback:
            break

    if use_exact_fallback:
        pairs = [
            (_sq_dist(vec, centroids[c_idx]), i, c_idx)
            for i, vec in enumerate(residuals)
            for c_idx in range(k)
        ]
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

    pairs.sort()
    assignments = [-1] * n
    counts = [0] * k
    assigned = 0
    total_pairs = len(pairs)
    pos = 0
    while pos < total_pairs and assigned < n:
        md0 = pairs[pos][0]
        end = pos + 1
        thresh = md0 * margin
        while end < total_pairs and pairs[end][0] <= thresh:
            next_thresh = pairs[end][0] * margin
            if next_thresh > thresh:
                thresh = next_thresh
            end += 1

        if end == pos + 1:
            _, i, c_idx = pairs[pos]
            if assignments[i] == -1 and counts[c_idx] < cap:
                assignments[i] = c_idx
                counts[c_idx] += 1
                assigned += 1
        else:
            exact_window = [
                (_sq_dist(residuals[i], centroids[c_idx]), i, c_idx)
                for _, i, c_idx in pairs[pos:end]
            ]
            exact_window.sort()
            for _, i, c_idx in exact_window:
                if assignments[i] == -1 and counts[c_idx] < cap:
                    assignments[i] = c_idx
                    counts[c_idx] += 1
                    assigned += 1
                    if assigned == n:
                        break
        pos = end

    return assignments


def _fit_kmeans_level(
    residuals: list[list[float]],
    k: int,
    max_iter: int,
    rng: random.Random,
    balanced: bool = False,
) -> tuple[list[int], list[list[float]]]:
    """Run Lloyd's k-means on residual vectors for a single quantization level."""
    n = len(residuals)
    dim = len(residuals[0])
    centroids = _kmeans_pp_init(residuals, k, rng)
    assignments = [-1] * n

    if balanced:
        for _ in range(max_iter):
            new_assignments = _assign_balanced(residuals, centroids, k)
            if new_assignments == assignments:
                break
            assignments = new_assignments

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

    mdist = math.dist
    isfinite = math.isfinite
    inf = math.inf
    dist_margin = 1.0 + max(1e-9, dim * 1e-12)
    tri_margin = 1.0 + max(1e-7, dim * 1e-11)
    two_tri_margin = 2.0 * tri_margin
    lb_shrink = 1.0 - 1e-12
    drift_inflate = 1.0 + 1e-12

    upper = [0.0] * n
    lower = [[0.0] * k for _ in range(n)]
    cc_dists = [[0.0] * k for _ in range(k)]
    has_bounds = False

    for _ in range(max_iter):
        changed = False

        # Pairwise centroid distances and half-min-distances s[c].
        s = [inf] * k
        cc_safe = True
        for c1 in range(k):
            c1_vec = centroids[c1]
            row1 = cc_dists[c1]
            row1[c1] = 0.0
            s1 = s[c1]
            for c2 in range(c1 + 1, k):
                d12 = mdist(c1_vec, centroids[c2])
                if not isfinite(d12) or d12 > _MAX_SAFE_DIST:
                    cc_safe = False
                row1[c2] = d12
                cc_dists[c2][c1] = d12
                if d12 < s1:
                    s1 = d12
                if d12 < s[c2]:
                    s[c2] = d12
            s[c1] = s1
        for c in range(k):
            s[c] *= 0.5

        if not cc_safe:
            has_bounds = False

        for i, vec in enumerate(residuals):
            l_row = lower[i]
            if has_bounds:
                best_c = assignments[i]
                u_i = upper[i]
                if (
                    _MIN_SAFE_DIST <= u_i <= _MAX_SAFE_DIST
                    and u_i * tri_margin < s[best_c]
                ):
                    continue

                tightened = False
                non_safe = not (_MIN_SAFE_DIST <= u_i <= _MAX_SAFE_DIST)
                if not non_safe:
                    cc_row = cc_dists[best_c]
                    need_exact = False
                    for c_idx in range(k):
                        if c_idx == best_c:
                            continue
                        u_m = u_i * tri_margin
                        if u_m < l_row[c_idx] or u_m < 0.5 * cc_row[c_idx]:
                            continue
                        if not tightened:
                            u_i = mdist(vec, centroids[best_c])
                            l_row[best_c] = u_i
                            tightened = True
                            if not (_MIN_SAFE_DIST <= u_i <= _MAX_SAFE_DIST):
                                non_safe = True
                                break
                            u_m = u_i * tri_margin
                            if u_m < l_row[c_idx] or u_m < 0.5 * cc_row[c_idx]:
                                continue
                        d = mdist(vec, centroids[c_idx])
                        l_row[c_idx] = d
                        if not (_MIN_SAFE_DIST <= d <= _MAX_SAFE_DIST):
                            non_safe = True
                            break
                        if d < u_i:
                            need_exact = u_i <= d * dist_margin
                            u_i = d
                            best_c = c_idx
                            cc_row = cc_dists[best_c]
                        elif d <= u_i * dist_margin:
                            need_exact = True

                if non_safe:
                    best_c = 0
                    best_sq = _sq_dist(vec, centroids[0])
                    for c_idx in range(1, k):
                        sq = _sq_dist(vec, centroids[c_idx])
                        if sq < best_sq:
                            best_sq = sq
                            best_c = c_idx
                    upper[i] = 0.0
                    for c_idx in range(k):
                        l_row[c_idx] = 0.0
                else:
                    if need_exact:
                        cutoff = u_i * dist_margin
                        best_c_exact = -1
                        best_sq = inf
                        for c_idx in range(k):
                            if l_row[c_idx] <= cutoff:
                                d = mdist(vec, centroids[c_idx])
                                l_row[c_idx] = d
                                if d <= cutoff:
                                    sq = _sq_dist(vec, centroids[c_idx])
                                    if sq < best_sq:
                                        best_sq = sq
                                        best_c_exact = c_idx
                        best_c = best_c_exact
                        u_i = l_row[best_c]
                    upper[i] = u_i

                if assignments[i] != best_c:
                    assignments[i] = best_c
                    changed = True
            else:
                best_c = 0
                best_d = mdist(vec, centroids[0])
                l_row[0] = best_d
                non_safe = not (cc_safe and _MIN_SAFE_DIST <= best_d <= _MAX_SAFE_DIST)
                need_exact = False
                if not non_safe:
                    cc_row = cc_dists[0]
                    for c_idx in range(1, k):
                        if cc_row[c_idx] > best_d * two_tri_margin:
                            l_row[c_idx] = (cc_row[c_idx] - best_d) * lb_shrink
                            continue
                        d = mdist(vec, centroids[c_idx])
                        l_row[c_idx] = d
                        if not (_MIN_SAFE_DIST <= d <= _MAX_SAFE_DIST):
                            non_safe = True
                            break
                        if d < best_d:
                            need_exact = best_d <= d * dist_margin
                            best_d = d
                            best_c = c_idx
                            cc_row = cc_dists[best_c]
                        elif d <= best_d * dist_margin:
                            need_exact = True

                if non_safe:
                    best_c = 0
                    best_sq = _sq_dist(vec, centroids[0])
                    for c_idx in range(1, k):
                        sq = _sq_dist(vec, centroids[c_idx])
                        if sq < best_sq:
                            best_sq = sq
                            best_c = c_idx
                    upper[i] = 0.0
                    for c_idx in range(k):
                        l_row[c_idx] = 0.0
                else:
                    if need_exact:
                        cutoff = best_d * dist_margin
                        best_c_exact = -1
                        best_sq = inf
                        for c_idx in range(k):
                            if l_row[c_idx] <= cutoff:
                                d = mdist(vec, centroids[c_idx])
                                l_row[c_idx] = d
                                if d <= cutoff:
                                    sq = _sq_dist(vec, centroids[c_idx])
                                    if sq < best_sq:
                                        best_sq = sq
                                        best_c_exact = c_idx
                        best_c = best_c_exact
                        best_d = l_row[best_c]
                    upper[i] = best_d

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

        drifts = [0.0] * k
        bounds_ok = True
        for c_idx in range(k):
            count = counts[c_idx]
            if count > 0:
                inv = 1.0 / count
                new_c = [val * inv for val in sums[c_idx]]
                dr = mdist(centroids[c_idx], new_c)
                if not isfinite(dr) or dr > _MAX_SAFE_DIST:
                    bounds_ok = False
                drifts[c_idx] = dr * drift_inflate if dr > 0.0 else 0.0
                centroids[c_idx] = new_c

        if bounds_ok:
            for i in range(n):
                upper[i] += drifts[assignments[i]]
                l_row = lower[i]
                for c_idx in range(k):
                    v = l_row[c_idx] - drifts[c_idx]
                    l_row[c_idx] = v if v > 0.0 else 0.0
            has_bounds = True
        else:
            has_bounds = False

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
