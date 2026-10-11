"""Sparse candidate assignment with expansion and explicit residual repair.

This is an approximation to geometric EMD, not an auction implementation or a
claim of subcubic runtime. Memory is bounded by O(N * max_candidates) edges;
dense costs are only allowed for small residuals and benchmark subsets.
"""

import json
import resource
import time
import tracemalloc

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def validate_permutation(permutation, n_points):
    permutation = np.asarray(permutation)
    if (permutation.shape != (n_points,)
            or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(n_points))):
        raise ValueError("assignment must be a genuine permutation of every target index")
    return permutation


def validate_clouds(source, target):
    source, target = (np.asarray(x, dtype=np.float64) for x in (source, target))
    if (source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3
            or not len(source) or not np.isfinite(source).all() or not np.isfinite(target).all()):
        raise ValueError("matching requires equally sized, finite [N, 3] clouds")
    return source, target


def distance_statistics(distances):
    distances = np.asarray(distances)
    return {"mean_distance": float(distances.mean()),
            "mean_squared_cost": float(np.square(distances).mean()),
            "p95_distance": float(np.quantile(distances, .95)),
            "p99_distance": float(np.quantile(distances, .99)),
            "max_distance": float(distances.max())}


def _candidate_graph(source, tree, k):
    distances, indices = tree.query(source, k=list(range(1, k + 1)), workers=1)
    n = len(source)
    # A positive constant preserves the objective for a fixed-size assignment,
    # and keeps zero-distance edges present in SciPy's sparse matching graph.
    weights = np.square(distances).ravel() + 1.0
    return csr_matrix((weights, indices.ravel(), np.arange(n + 1) * k), shape=(n, n))


def _resolve_candidates(rows, distances, indices, permutation):
    """Parallel proposals; each target accepts its closest remaining bidder."""
    free = np.ones(len(permutation), dtype=bool)
    free[permutation[permutation >= 0]] = False
    active = np.arange(len(rows))
    while len(active):
        costs = np.where(free[indices[active]], distances[active], np.inf)
        rank = np.argmin(costs, axis=1)
        bids = costs[np.arange(len(active)), rank]
        valid = np.isfinite(bids)
        if not np.any(valid):
            break
        bidders = active[valid]
        columns = indices[bidders, rank[valid]]
        # Target, distance, then source-index tie breaking; no duplicate target
        # can win twice within a round. Losers expand through their candidates.
        order = np.lexsort((rows[bidders], bids[valid], columns))
        first = np.r_[True, columns[order][1:] != columns[order][:-1]]
        winners = order[first]
        permutation[rows[bidders[winners]]] = columns[winners]
        free[columns[winners]] = False
        active = active[permutation[rows[active]] < 0]


def _improve_swaps(source, target, permutation, *, candidates, passes):
    """Accept disjoint pair swaps only when their squared cost decreases."""
    n, total = len(source), 0
    nearest = cKDTree(target).query(source, k=list(range(1, min(candidates, n) + 1)), workers=1)[1]
    rows = np.repeat(np.arange(n), nearest.shape[1])
    columns = nearest.ravel()
    for _ in range(passes):
        inverse = np.empty(n, dtype=np.int32)
        inverse[permutation] = np.arange(n)
        partners = inverse[columns]
        current_cost = np.square(source - target[permutation]).sum(axis=1)
        swapped_cost = (np.square(source[rows] - target[columns]).sum(axis=1)
                        + np.square(source[partners] - target[permutation[rows]]).sum(axis=1))
        improvement = current_cost[rows] + current_cost[partners] - swapped_cost
        edges = np.flatnonzero(improvement > 1e-14)
        edges = edges[np.argsort(-improvement[edges], kind="stable")]
        used = np.zeros(n, dtype=bool)
        for edge in edges:
            a, b = int(rows[edge]), int(partners[edge])
            if a != b and not used[a] and not used[b]:
                permutation[a], permutation[b] = permutation[b], permutation[a]
                used[a] = used[b] = True
                total += 1
    return total


def _repair(source, target, permutation, exact_limit):
    """Resolve only unassigned rows against unused columns; no duplicates survive."""
    initial_count = int(np.count_nonzero(permutation < 0))
    rounds = 0
    while np.any(permutation < 0):
        rows = np.flatnonzero(permutation < 0)
        used = np.zeros(len(target), dtype=bool)
        used[permutation[permutation >= 0]] = True
        cols = np.flatnonzero(~used)
        if len(rows) != len(cols):
            raise ValueError("partial matching has duplicate targets")
        if len(rows) <= exact_limit:
            r, c = linear_sum_assignment(cdist(source[rows], target[cols], "sqeuclidean"))
            permutation[rows[r]] = cols[c]
            break
        # Resolve nearest-candidate conflicts by distance, then rebuild the tree
        # against remaining unused targets. Every round assigns at least one row.
        k = min(16, len(cols))
        d, c = cKDTree(target[cols]).query(source[rows], k=list(range(1, k + 1)), workers=1)
        local_rows = np.repeat(np.arange(len(rows)), k)
        local_cols = c.ravel()
        assigned_rows, assigned_cols = set(), set()
        for edge in np.argsort(d.ravel(), kind="stable"):
            r, column = int(local_rows[edge]), int(local_cols[edge])
            if r not in assigned_rows and column not in assigned_cols:
                permutation[rows[r]] = cols[column]
                assigned_rows.add(r)
                assigned_cols.add(column)
        if not assigned_rows:
            raise RuntimeError("residual repair made no progress")
        rounds += 1
    return initial_count, rounds


def match_points(source, target, settings):
    source, target = validate_clouds(source, target)
    if settings.get("method") != "sparse_candidates_v2":
        raise ValueError("unsupported matching method")
    initial, maximum = int(settings["initial_candidates"]), int(settings["max_candidates"])
    exact_limit = int(settings["residual_exact_limit"])
    swap_candidates, swap_passes = int(settings.get("swap_candidates", 16)), int(settings.get("swap_passes", 2))
    if (not 1 <= initial <= maximum or not 1 <= exact_limit <= 1024
            or swap_candidates < 1 or swap_passes < 0):
        raise ValueError("invalid candidate counts or residual exact limit (maximum 1024)")
    started = time.perf_counter()
    tree, n = cKDTree(target), len(source)
    k, cap = min(initial, n), min(maximum, n)
    permutation = np.full(n, -1, dtype=np.int32)
    expansions = 0
    while True:
        if n <= exact_limit:
            # Sparse minimum-cost solves are economical on benchmark-sized
            # clouds; avoid their potentially long augmenting paths at 16K.
            try:
                rows, cols = min_weight_full_bipartite_matching(_candidate_graph(source, tree, k))
                permutation[rows] = cols
                break
            except ValueError:
                pass
        rows = np.flatnonzero(permutation < 0)
        distances, indices = tree.query(source[rows], k=list(range(1, k + 1)), workers=1)
        _resolve_candidates(rows, distances, indices, permutation)
        if np.all(permutation >= 0):
            break
        if k >= cap:
            break
        k = min(k * 2, cap)
        expansions += 1
    repair_count, rounds = _repair(source, target, permutation, exact_limit)
    swaps = _improve_swaps(source, target, permutation, candidates=swap_candidates, passes=swap_passes)
    validate_permutation(permutation, n)
    distances = np.linalg.norm(source - target[permutation], axis=1)
    return permutation, {"valid_permutation": True, "n_points": n,
                         "runtime_seconds": time.perf_counter() - started,
                         "candidate_count": k, "candidate_expansions": expansions,
                         "repair_fraction": repair_count / n, "repair_rounds": rounds,
                         "accepted_cost_reducing_swaps": swaps,
                         **distance_statistics(distances)}


def benchmark(source, target, settings, *, subset_points=256, seed=0):
    """Run in an isolated CPU process for meaningful matching peak RSS."""
    source, target = validate_clouds(source, target)
    tracemalloc.start()
    permutation, metrics = match_points(source, target, settings)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # Linux ru_maxrss is KiB; this includes the worker's Python/SciPy baseline.
    metrics["peak_process_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    metrics["peak_traced_allocation_mib"] = peak / 1024 ** 2
    rng = np.random.default_rng(seed)
    random_distances = np.linalg.norm(source - target[rng.permutation(len(target))], axis=1)
    nearest = cKDTree(target).query(source, workers=1)[0]
    size = min(int(subset_points), len(source), 1024)
    if size < 1:
        raise ValueError("benchmark subset_points must be positive")
    # Independently subsampled equal-cardinality clouds form the SAME small
    # assignment problem for the approximate and exact solvers.
    a = source[rng.choice(len(source), size, replace=False)]
    b = target[rng.choice(len(target), size, replace=False)]
    subset_permutation, subset_metrics = match_points(a, b, settings)
    rows, cols = linear_sum_assignment(cdist(a, b, "sqeuclidean"))
    exact_cost = float(np.square(a[rows] - b[cols]).sum(axis=1).mean())
    return {"assignment": metrics, "random_pairing": distance_statistics(random_distances),
            "unconstrained_nn_lower_bound": distance_statistics(nearest),
            "small_subset": {"n_points": size, "approximate_cost": subset_metrics["mean_squared_cost"],
                             "exact_cost": exact_cost,
                             "relative_cost_gap": (subset_metrics["mean_squared_cost"] - exact_cost) / max(exact_cost, 1e-15),
                             "valid_permutation": True}}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Isolated matching benchmark worker")
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as payload:
        result = benchmark(payload["source"], payload["target"],
                           json.loads(str(payload["settings"])),
                           subset_points=int(payload["subset_points"]))
    from pathlib import Path
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
