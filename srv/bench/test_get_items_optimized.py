import gc
import sys
import time
import tracemalloc
import unittest

import numpy as np

sys.path.insert(0, "/srv/fb2/morning2011/0441-hnswlib-1-866089a1")
import hnswlib

N = 20000
DIM = 128


class GetItemsOptimizationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(42)
        cls.rng = rng
        cls.data = rng.random((N, DIM), dtype=np.float32)
        cls.labels = np.arange(N, dtype=np.uint64)
        cls.index = hnswlib.Index(space="l2", dim=DIM)
        cls.index.init_index(max_elements=N, ef_construction=100, M=16)
        cls.index.add_items(cls.data, cls.labels)

    def test_shape_matches_request_and_dim(self):
        for req in (self.labels, self.labels[:1], self.labels[:100],
                    self.labels[::7], np.array([], dtype=np.uint64)):
            out = self.index.get_items(req)
            self.assertIsInstance(out, np.ndarray)
            self.assertEqual(out.shape, (len(req), DIM))
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(out.flags["C_CONTIGUOUS"])

    def test_no_ids_returns_request_shape(self):
        # Requested labels count is zero; shape must still be (0, index dim).
        out = self.index.get_items()
        self.assertEqual(out.shape, (0, DIM))
        self.assertEqual(out.dtype, np.float32)

    def test_bit_exact_values_and_order(self):
        perm = self.rng.permutation(N)
        req_labels = self.labels[perm]
        out = self.index.get_items(req_labels)
        # Exact equality: stored float32 bits must be preserved.
        self.assertTrue(np.array_equal(out, self.data[perm]))
        self.assertEqual(
            out.view(np.uint32).tolist(),
            self.data[perm].view(np.uint32).tolist(),
        )

    def test_subset_order(self):
        req = np.array([123, 0, 19999, 7, 7, 42], dtype=np.uint64)
        out = self.index.get_items(req)
        self.assertEqual(out.shape, (len(req), DIM))
        self.assertTrue(np.array_equal(out, self.data[req]))

    def test_list_return_unchanged(self):
        req = self.labels[:5]
        lst = self.index.get_items(req, return_type="list")
        self.assertIsInstance(lst, list)
        self.assertEqual(len(lst), 5)
        self.assertTrue(all(isinstance(row, list) for row in lst))
        self.assertTrue(all(len(row) == DIM for row in lst))
        for i, row in enumerate(lst):
            self.assertTrue(np.array_equal(np.asarray(row, dtype=np.float32),
                                           self.data[i]))

    def test_list_label_error(self):
        with self.assertRaises(RuntimeError):
            self.index.get_items([1, 99999999], return_type="list")

    def test_missing_label_raises(self):
        with self.assertRaises(RuntimeError):
            self.index.get_items(np.array([0, 99999999], dtype=np.uint64))
        # Bad label at the end is detected too.
        with self.assertRaises(RuntimeError):
            self.index.get_items(np.array([1, 2, 42424242], dtype=np.uint64))

    def test_deleted_label_raises(self):
        idx = hnswlib.Index(space="l2", dim=DIM)
        idx.init_index(max_elements=10, ef_construction=100, M=16)
        d = self.data[:10].copy()
        idx.add_items(d, np.arange(10, dtype=np.uint64))
        idx.mark_deleted(3)
        with self.assertRaises(RuntimeError):
            idx.get_items(np.array([3], dtype=np.uint64))
        # Sibling labels still return correctly.
        out = idx.get_items(np.array([0, 4], dtype=np.uint64))
        self.assertTrue(np.array_equal(out, d[[0, 4]]))
        idx.unmark_deleted(3)
        out = idx.get_items(np.array([3], dtype=np.uint64))
        self.assertTrue(np.array_equal(out, d[[3]]))

    def test_scalar_label_rejected(self):
        with self.assertRaises(ValueError):
            self.index.get_items(self.labels[0])
        with self.assertRaises(ValueError):
            self.index.get_items(np.uint64(5))

    def test_bad_return_type(self):
        with self.assertRaises(ValueError):
            self.index.get_items(self.labels[:1], return_type="bogus")

    def test_result_is_independent(self):
        req = self.labels[:50]
        out = self.index.get_items(req)
        out[:] = 0
        again = self.index.get_items(req)
        self.assertTrue(np.array_equal(again, self.data[:50]))
        del out, again
        gc.collect()

    def test_initialized_empty_index_raises(self):
        # Public behavior per bindings_test_getdata: get_items before any
        # items were added raises (label lookup fails on an empty index).
        idx = hnswlib.Index(space="l2", dim=DIM)
        idx.init_index(max_elements=10, ef_construction=100, M=16)
        with self.assertRaises(Exception):
            idx.get_items(np.arange(3, dtype=np.uint64))
        # Zero requested labels is fine even on an empty index.
        self.assertEqual(idx.get_items().shape, (0, DIM))

    def test_all_spaces_roundtrip(self):
        d = self.rng.random((100, DIM), dtype=np.float32)
        for space in ("l2", "ip", "cosine"):
            idx = hnswlib.Index(space=space, dim=DIM)
            idx.init_index(max_elements=100, ef_construction=100, M=16)
            idx.add_items(d, np.arange(100, dtype=np.uint64))
            req = np.arange(100, dtype=np.uint64)[::-1]
            out = idx.get_items(req)
            self.assertEqual(out.shape, (100, DIM))
            if space == "cosine":
                # Stored vectors are L2-normalized; the C++ normalization
                # operation order differs from numpy by at most one ULP.
                norms = np.linalg.norm(d, axis=1, keepdims=True)
                np.testing.assert_allclose(out, (d / norms)[req], rtol=0,
                                           atol=np.finfo(np.float32).eps)
                # Re-fetching returns the exact same stored float32 bits.
                again = idx.get_items(req)
                self.assertEqual(out.view(np.uint32).tolist(),
                                 again.view(np.uint32).tolist())
            else:
                self.assertTrue(np.array_equal(out, d[req]), space)

    def test_non_contiguous_and_list_inputs(self):
        strided = self.labels[::123]
        out = self.index.get_items(strided)
        self.assertTrue(np.array_equal(out, self.data[::123]))
        py_list = [10, 20, 30]
        out = self.index.get_items(py_list)
        self.assertTrue(np.array_equal(out, self.data[py_list]))

    def test_performance(self):
        # Warm up.
        self.index.get_items(self.labels)
        times = []
        for _ in range(30):
            t0 = time.perf_counter()
            r = self.index.get_items(self.labels)
            times.append(time.perf_counter() - t0)
            self.assertEqual(r.shape, (N, DIM))
        times.sort()
        med = times[len(times) // 2]
        print(f"\nget_items(20000x128) min={times[0]*1000:.4f}ms "
              f"median={med*1000:.4f}ms")
        self.assertLessEqual(times[0], 0.018)

    def test_tracked_memory_peak(self):
        gc.collect()
        tracemalloc.start(25)
        base_cur, base_peak = tracemalloc.get_traced_memory()
        r = self.index.get_items(self.labels)
        cur, peak = tracemalloc.get_traced_memory()
        added_peak = peak - base_peak
        tracemalloc.stop()
        print(f"\ntracemalloc added peak={added_peak/1e6:.2f} MB "
              f"(result {r.nbytes/1e6:.2f} MB)")
        self.assertEqual(r.shape, (N, DIM))
        self.assertLessEqual(added_peak, 15 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main(verbosity=2)
