"""Acceptance benchmark / checks for filtered knn_query.

Covers:
  * native label-set filter performance (HNSW + BF, 1 and 4 threads)
  * itemwise equivalence with the equivalent Python callable filter
  * RSS growth after repeated failing filtered calls
  * normal queries still work after the failures

Run from the repo root with the project venv:
    .venv/bin/python -I task_scripts/bench_filter.py
"""
import gc
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
import hnswlib


def rss_mb():
    # ru_maxrss is KB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_indices(num_elements, dim, seed=0):
    rng = np.random.default_rng(seed)
    data = rng.random((num_elements, dim), dtype=np.float32)
    hnsw = hnswlib.Index(space="l2", dim=dim)
    hnsw.init_index(max_elements=num_elements, ef_construction=200, M=16)
    hnsw.set_ef(10)
    hnsw.add_items(data, num_threads=4)
    bf = hnswlib.BFIndex(space="l2", dim=dim)
    bf.init_index(max_elements=num_elements)
    bf.add_items(data)
    return data, hnsw, bf


def timed(index, queries, k, num_threads, filter_obj, repeats=5):
    # warmup
    index.knn_query(queries[:4], k=k, num_threads=num_threads, filter=filter_obj)
    best = float("inf")
    labels = distances = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        labels, distances = index.knn_query(
            queries, k=k, num_threads=num_threads, filter=filter_obj
        )
        best = min(best, time.perf_counter() - t0)
    return best, labels, distances


def main():
    num_elements, dim, nq, k = 50000, 32, 2000, 10
    data, hnsw, bf = build_indices(num_elements, dim)
    rng = np.random.default_rng(1)
    queries = rng.random((nq, dim), dtype=np.float32)

    half_np = np.arange(0, num_elements, 2, dtype=np.uint64)
    half_list = half_np.tolist()
    half_set = set(half_list)
    callable_filter = lambda label: label in half_set  # noqa: E731

    print("=== performance: native label-set filter (half of labels allowed) ===")
    t4, l4, d4 = timed(hnsw, queries, k, 4, half_np)
    print(f"HNSW label-set 4 threads : {t4:.4f}s   (budget 0.06s)")
    t1, l1, d1 = timed(hnsw, queries, k, 1, half_np)
    print(f"HNSW label-set 1 thread  : {t1:.4f}s   (budget 0.15s)")
    tbf4, lbf4, dbf4 = timed(bf, queries, k, 4, half_np)
    print(f"BF    label-set 4 threads: {tbf4:.4f}s")
    tbf1, lbf1, dbf1 = timed(bf, queries, k, 1, half_np)
    print(f"BF    label-set 1 thread : {tbf1:.4f}s")

    print()
    print("=== equivalence: label-set vs equivalent Python callable ===")
    # single thread so both paths traverse the graph identically
    lc, dc = timed(hnsw, queries, k, 1, callable_filter, repeats=1)[1:]
    assert np.array_equal(l1, lc), "HNSW labels differ between filter types"
    assert np.allclose(d1, dc, rtol=1e-6, atol=1e-6), "HNSW distances differ"
    print("HNSW: labels and distances itemwise identical")

    lbc, dbc = timed(bf, queries, k, 1, callable_filter, repeats=1)[1:]
    assert np.array_equal(lbf1, lbc), "BF labels differ between filter types"
    assert np.allclose(dbf1, dbc, rtol=1e-6, atol=1e-6), "BF distances differ"
    print("BF   : labels and distances itemwise identical")

    print()
    print("=== accepted input container types ===")
    base_labels, _ = hnsw.knn_query(queries[:8], k=k, num_threads=1, filter=half_np)
    for name, obj in [("list", half_list), ("tuple", tuple(half_list)),
                      ("set", half_set), ("int64 array", half_np.astype(np.int64))]:
        lo, _ = hnsw.knn_query(queries[:8], k=k, num_threads=1, filter=obj)
        assert np.array_equal(lo, base_labels), name
        print(f"  {name}: ok")
    try:
        hnsw.knn_query(queries[:2], k=k, filter=12345)
    except (TypeError, ValueError):
        print("  invalid filter rejected: ok")
    else:
        raise AssertionError("invalid filter was not rejected")

    print()
    print("=== memory: 300 failing calls (only 5 allowed labels, k=10) ===")
    few_allowed = np.arange(5, dtype=np.uint64)
    gc.collect()
    rss0 = rss_mb()
    failures = 0
    for _ in range(300):
        try:
            hnsw.knn_query(queries[:8], k=k, num_threads=4, filter=few_allowed)
        except RuntimeError:
            failures += 1
    rss1 = rss_mb()
    growth_hnsw = rss1 - rss0
    print(f"HNSW failures={failures}, RSS growth: {growth_hnsw:.2f} MB (budget 2 MB)")
    assert failures == 300

    rss2 = rss_mb()
    bf_failures = 0
    for _ in range(300):
        try:
            bf.knn_query(queries[:8], k=k, num_threads=4, filter=few_allowed)
        except RuntimeError:
            bf_failures += 1
    rss3 = rss_mb()
    growth_bf = rss3 - rss2
    print(f"BF   failures={bf_failures}, RSS growth: {growth_bf:.2f} MB (budget 2 MB)")
    assert bf_failures == 300

    print()
    print("=== normal queries after failures ===")
    labels, distances = hnsw.knn_query(queries, k=k, num_threads=4)
    assert labels.shape == (nq, k) and distances.shape == (nq, k)
    labels_bf, distances_bf = bf.knn_query(queries, k=k, num_threads=4)
    assert labels_bf.shape == (nq, k)
    print("both indices still serve queries: ok")

    print()
    print("=== acceptance summary ===")
    ok = t4 <= 0.06 and t1 <= 0.15 and growth_hnsw <= 2.0 and growth_bf <= 2.0
    print(f"HNSW 4-thread budget: {'PASS' if t4 <= 0.06 else 'FAIL'} ({t4:.4f}s <= 0.06s)")
    print(f"HNSW 1-thread budget: {'PASS' if t1 <= 0.15 else 'FAIL'} ({t1:.4f}s <= 0.15s)")
    print(f"HNSW leak budget   : {'PASS' if growth_hnsw <= 2.0 else 'FAIL'} ({growth_hnsw:.2f} MB <= 2 MB)")
    print(f"BF    leak budget  : {'PASS' if growth_bf <= 2.0 else 'FAIL'} ({growth_bf:.2f} MB <= 2 MB)")
    print("ALL ACCEPTANCE CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
