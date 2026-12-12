import unittest

import numpy as np

import hnswlib


class AllowedLabelsFilterTestCase(unittest.TestCase):
    def setUp(self):
        self.dim = 16
        self.num_elements = 2000
        rng = np.random.default_rng(123)
        self.data = rng.random((self.num_elements, self.dim)).astype(np.float32)
        self.queries = rng.random((100, self.dim)).astype(np.float32)

        self.hnsw_index = hnswlib.Index(space="l2", dim=self.dim)
        self.hnsw_index.init_index(
            max_elements=self.num_elements, ef_construction=100, M=16)
        self.hnsw_index.set_ef(20)
        self.hnsw_index.add_items(self.data, num_threads=2)

        self.bf_index = hnswlib.BFIndex(space="l2", dim=self.dim)
        self.bf_index.init_index(max_elements=self.num_elements)
        self.bf_index.add_items(self.data)

        # every third label is allowed
        self.allowed = list(range(0, self.num_elements, 3))
        self.allowed_set = set(self.allowed)

    def _check_equivalent(self, index, filter_obj):
        k = 5
        labels_set, distances_set = index.knn_query(
            self.queries, k=k, num_threads=1, filter=filter_obj)
        labels_callable, distances_callable = index.knn_query(
            self.queries, k=k, num_threads=1,
            filter=lambda label: label in self.allowed_set)
        np.testing.assert_array_equal(labels_set, labels_callable)
        np.testing.assert_allclose(distances_set, distances_callable,
                                   rtol=1e-6, atol=1e-6)
        # every returned label must be part of the allowed label collection
        for label in labels_set.reshape(-1):
            self.assertIn(int(label), self.allowed_set)

    def test_hnsw_numpy_array_equivalent_to_callable(self):
        self._check_equivalent(
            self.hnsw_index, np.asarray(self.allowed, dtype=np.uint64))

    def test_bf_numpy_array_equivalent_to_callable(self):
        self._check_equivalent(
            self.bf_index, np.asarray(self.allowed, dtype=np.uint64))

    def test_supported_iterable_containers(self):
        array_labels, _ = self.hnsw_index.knn_query(
            self.queries[:8], k=4, num_threads=1,
            filter=np.asarray(self.allowed, dtype=np.uint64))
        for container in (
            self.allowed,
            tuple(self.allowed),
            self.allowed_set,
            frozenset(self.allowed),
            np.asarray(self.allowed, dtype=np.int64),
        ):
            labels, _ = self.hnsw_index.knn_query(
                self.queries[:8], k=4, num_threads=1, filter=container)
            np.testing.assert_array_equal(labels, array_labels)

    def test_multithreaded_results_match_single_threaded(self):
        filter_obj = np.asarray(self.allowed, dtype=np.uint64)
        for index in (self.hnsw_index, self.bf_index):
            labels_one, distances_one = index.knn_query(
                self.queries, k=6, num_threads=1, filter=filter_obj)
            labels_many, distances_many = index.knn_query(
                self.queries, k=6, num_threads=4, filter=filter_obj)
            np.testing.assert_array_equal(labels_one, labels_many)
            np.testing.assert_allclose(
                distances_one, distances_many, rtol=1e-6, atol=1e-6)

    def test_empty_allowed_collection(self):
        for index in (self.hnsw_index, self.bf_index):
            with self.assertRaises(RuntimeError):
                index.knn_query(
                    self.queries[:4], k=1, num_threads=4,
                    filter=np.asarray([], dtype=np.uint64))

    def test_unknown_labels_are_simply_ignored(self):
        allowed_with_unknowns = self.allowed + [
            self.num_elements + 10, self.num_elements + 20]
        labels_known, _ = self.hnsw_index.knn_query(
            self.queries[:4], k=4, num_threads=1,
            filter=np.asarray(self.allowed, dtype=np.uint64))
        labels_mixed, _ = self.hnsw_index.knn_query(
            self.queries[:4], k=4, num_threads=1,
            filter=np.asarray(allowed_with_unknowns, dtype=np.uint64))
        np.testing.assert_array_equal(labels_known, labels_mixed)

    def test_insufficient_allowed_neighbors_raises_and_recovers(self):
        # only two allowed labels while k=10 cannot be satisfied
        few_allowed = np.asarray([0, 1], dtype=np.uint64)
        for index in (self.hnsw_index, self.bf_index):
            for _ in range(25):
                with self.assertRaises(RuntimeError):
                    index.knn_query(
                        self.queries[:8], k=10, num_threads=4,
                        filter=few_allowed)
            # ordinary and filtered queries still work afterwards
            labels, distances = index.knn_query(
                self.queries, k=3, num_threads=4)
            self.assertEqual(labels.shape, (len(self.queries), 3))
            self.assertEqual(distances.shape, (len(self.queries), 3))
            labels_filtered, _ = index.knn_query(
                self.queries, k=2, num_threads=4,
                filter=np.asarray(self.allowed, dtype=np.uint64))
            self.assertEqual(labels_filtered.shape, (len(self.queries), 2))

    def test_callable_filter_still_supported(self):
        # regression: the pre-existing Python callable filter API must keep
        # working for both index types
        callable_filter = lambda label: label % 2 == 0  # noqa: E731
        labels, _ = self.hnsw_index.knn_query(
            self.data[:50], k=1, num_threads=1, filter=callable_filter)
        self.assertEqual(np.max(np.mod(labels, 2)), 0)
        labels_bf, _ = self.bf_index.knn_query(
            self.data[:50], k=1, num_threads=1, filter=callable_filter)
        self.assertEqual(np.max(np.mod(labels_bf, 2)), 0)

    def test_invalid_filter_rejected(self):
        for bad_filter in (12345, 3.14, object()):
            with self.assertRaises((TypeError, ValueError)):
                self.hnsw_index.knn_query(
                    self.queries[:2], k=1, filter=bad_filter)

    def test_none_filter_means_unfiltered(self):
        labels_none, _ = self.hnsw_index.knn_query(
            self.queries[:4], k=4, num_threads=1, filter=None)
        labels_default, _ = self.hnsw_index.knn_query(
            self.queries[:4], k=4, num_threads=1)
        np.testing.assert_array_equal(labels_none, labels_default)


if __name__ == "__main__":
    unittest.main()
