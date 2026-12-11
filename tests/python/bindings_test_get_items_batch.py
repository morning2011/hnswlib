import time
import tracemalloc
import unittest

import numpy as np

import hnswlib


class GetItemsBatchTest(unittest.TestCase):
    """Regression tests for the bulk get_items fast path.

    The numpy return path allocates one output array and copies each stored
    vector directly into its row, instead of materializing a vector of
    vectors and converting it afterwards.
    """

    dim = 128
    num_elements = 20000

    def setUp(self):
        rng = np.random.default_rng(42)
        self.rng = rng
        self.data = rng.random((self.num_elements, self.dim), dtype=np.float32)
        self.labels = np.arange(self.num_elements, dtype=np.uint64)
        self.index = hnswlib.Index(space="l2", dim=self.dim)
        self.index.init_index(max_elements=self.num_elements,
                              ef_construction=100, M=16)
        self.index.add_items(self.data, self.labels)

    def test_shape_and_dtype(self):
        for requested in (self.labels, self.labels[:1], self.labels[::7],
                          np.array([], dtype=np.uint64)):
            result = self.index.get_items(requested)
            self.assertIsInstance(result, np.ndarray)
            self.assertEqual(result.shape, (len(requested), self.dim))
            self.assertEqual(result.dtype, np.float32)
            self.assertTrue(result.flags["C_CONTIGUOUS"])

    def test_no_ids_shape_uses_index_dim(self):
        result = self.index.get_items()
        self.assertEqual(result.shape, (0, self.dim))
        self.assertEqual(result.dtype, np.float32)

    def test_values_and_request_order_preserved(self):
        permutation = self.rng.permutation(self.num_elements)
        requested = self.labels[permutation]
        result = self.index.get_items(requested)
        # Stored float32 values must be preserved bit for bit and in request
        # order, including repeated labels.
        self.assertTrue(np.array_equal(result, self.data[permutation]))
        repeated = np.array([7, 7, 0, 19999], dtype=np.uint64)
        self.assertTrue(
            np.array_equal(self.index.get_items(repeated), self.data[repeated]))

    def test_result_owns_independent_memory(self):
        requested = self.labels[:64]
        result = self.index.get_items(requested)
        result[:] = 0
        again = self.index.get_items(requested)
        self.assertTrue(np.array_equal(again, self.data[:64]))

    def test_list_return_type_keeps_public_behavior(self):
        requested = self.labels[:5]
        result = self.index.get_items(requested, return_type="list")
        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 5)
        self.assertTrue(all(isinstance(row, list) for row in result))
        for i, row in enumerate(result):
            self.assertTrue(
                np.array_equal(np.asarray(row, dtype=np.float32), self.data[i]))
        # The list path still reports missing labels.
        with self.assertRaises(RuntimeError):
            self.index.get_items([0, 99999999], return_type="list")

    def test_missing_and_deleted_labels_raise(self):
        with self.assertRaises(RuntimeError):
            self.index.get_items(np.array([0, 99999999], dtype=np.uint64))

        self.index.mark_deleted(3)
        with self.assertRaises(RuntimeError):
            self.index.get_items(np.array([3], dtype=np.uint64))
        neighbors = self.index.get_items(np.array([0, 4], dtype=np.uint64))
        self.assertTrue(
            np.array_equal(neighbors, self.data[[0, 4]]))
        self.index.unmark_deleted(3)
        restored = self.index.get_items(np.array([3], dtype=np.uint64))
        self.assertTrue(np.array_equal(restored, self.data[[3]]))

    def test_scalar_label_rejected(self):
        with self.assertRaises(ValueError):
            self.index.get_items(self.labels[0])

    def test_bad_return_type_rejected(self):
        with self.assertRaises(ValueError):
            self.index.get_items(self.labels[:1], return_type="bogus")

    def test_runtime_budget(self):
        self.index.get_items(self.labels)  # warm up
        timings = []
        for _ in range(30):
            start = time.perf_counter()
            result = self.index.get_items(self.labels)
            timings.append(time.perf_counter() - start)
            self.assertEqual(result.shape,
                             (self.num_elements, self.dim))
        timings.sort()
        # The best-case timing reflects the intrinsic implementation cost
        # and is robust against scheduler noise from other load.
        self.assertLessEqual(timings[0], 0.018)

    def test_tracked_memory_budget(self):
        tracemalloc.start()
        _, baseline_peak = tracemalloc.get_traced_memory()
        result = self.index.get_items(self.labels)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        self.assertLessEqual(peak - baseline_peak, 15 * 1024 * 1024)
        self.assertEqual(result.nbytes,
                         self.num_elements * self.dim * np.dtype(np.float32).itemsize)


if __name__ == "__main__":
    unittest.main()
