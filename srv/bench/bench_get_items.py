import sys
import time
import tracemalloc

import numpy as np

sys.path.insert(0, "/srv/fb2/morning2011/0441-hnswlib-1-866089a1")
import hnswlib

N = 20000
DIM = 128

rng = np.random.default_rng(0)
data = rng.random((N, DIM), dtype=np.float32)
labels = np.arange(N, dtype=np.uint64)

p = hnswlib.Index(space="l2", dim=DIM)
p.init_index(max_elements=N, ef_construction=100, M=16)
p.add_items(data, labels)

# correctness
out = p.get_items(labels)
assert out.shape == (N, DIM), out.shape
assert out.dtype == np.float32
assert np.array_equal(out, data)
assert out.flags["C_CONTIGUOUS"]

# ordering with shuffled labels
perm = rng.permutation(N)
out2 = p.get_items(labels[perm])
assert np.array_equal(out2, data[perm])

# timing
best = min((lambda: (lambda t0: (time.perf_counter() - t0))(time.perf_counter()))() for _ in range(1))
times = []
for _ in range(20):
    t0 = time.perf_counter()
    r = p.get_items(labels)
    times.append(time.perf_counter() - t0)
times.sort()
print(f"time min={times[0]*1000:.4f}ms median={times[len(times)//2]*1000:.4f}ms")

# tracemalloc peak attributable to the call
tracemalloc.start(25)
base_cur, base_peak = tracemalloc.get_traced_memory()
r = p.get_items(labels)
cur, peak = tracemalloc.get_traced_memory()
print(f"tracemalloc added peak={(peak - base_peak)/1e6:.2f} MB; result size={r.nbytes/1e6:.2f} MB")
tracemalloc.stop()

# list path still works
lst = p.get_items(labels[:3], return_type="list")
assert isinstance(lst, list) and isinstance(lst[0], list) and len(lst) == 3

# label errors still raise
try:
    p.get_items(np.array([1, 99999999], dtype=np.uint64))
    raise SystemExit("ERROR: expected exception for bad label")
except RuntimeError as e:
    print("bad label raises RuntimeError:", e)

# scalar label
try:
    p.get_items(labels[0])
    raise SystemExit("ERROR: expected ValueError for scalar")
except ValueError as e:
    print("scalar raises ValueError:", e)

# no ids -> empty shape (0, dim)
empty = p.get_items()
print("no-ids result shape:", empty.shape, type(empty).__name__)

# bad return_type
try:
    p.get_items(labels, return_type="bogus")
except ValueError as e:
    print("bad return_type raises ValueError:", e)
