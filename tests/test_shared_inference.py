import unittest

import numpy as np

from digalpha.book_replay import same
from digalpha.book_grid_benchmark import benchmark_book_grid
from digalpha.inference_comparison import comparison_protocol, method_intervals
from digalpha.studentized import paired_studentized_intervals
from digalpha.studentized_shared import studentized_book_intervals, book_inference_grid


class SharedInferenceTests(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(218).normal(.003, .04, (117, 8))
        self.pairs = [(0, 1), (2, 1), (3, 1), (4, 2), (0, 4), (3, 1)]
        self.methods = comparison_protocol()['methods']

    def test_complete_grid_equivalence_for_layouts_reused_and_duplicate_pairs(self):
        for x in (self.x, np.asfortranarray(self.x), self.x[::-1]):
            a, b = x[:, [p[0] for p in self.pairs]], x[:, [p[1] for p in self.pairs]]
            expected = {name: method_intervals(a, b, spec, 99, 871) for name, spec in self.methods.items()}
            same(expected, book_inference_grid(x, self.pairs, self.methods, repeats=99, seed=871), 'all grid fields')
            same(paired_studentized_intervals(a, b, repeats=99), studentized_book_intervals(x, self.pairs, repeats=99), 'standalone shared books')

    def test_unused_books_and_method_order_do_not_change_inference(self):
        original = book_inference_grid(self.x, self.pairs, self.methods, repeats=99)
        extended = np.column_stack([self.x, np.zeros(117)])
        reversed_methods = dict(reversed(list(self.methods.items())))
        same(original, book_inference_grid(extended, self.pairs, reversed_methods, repeats=99), 'identity-based reuse')

    def test_lag_zero_single_method_and_distinct_identical_books(self):
        methods = {'test': {'type': 'studentized', 'block_length': 1, 'hac_lags': 0}}
        expected = method_intervals(self.x[:, :1], self.x[:, 1:2], methods['test'], 99, 109)
        same(expected, book_inference_grid(self.x, [(0, 1)], methods, repeats=99)['test'], 'lag zero')
        x = self.x.copy(); x[:, 1] = x[:, 0]
        with self.assertRaisesRegex(ValueError, 'paired influence'):
            studentized_book_intervals(x, [(0, 1)], repeats=99)

    def test_invalid_book_indices_settings_and_draw_bounds(self):
        for pairs in ([], [(0, 0)], [(0, 99)], [(True, 1)], [(0., 1)], [(0, 1, 2)]):
            with self.assertRaises(ValueError):
                book_inference_grid(self.x, pairs, self.methods, repeats=99)
        for bad in ({}, {'x': {'type': 'studentized', 'block_length': 12, 'hac_lags': True}},
                    {'x': {'type': 'unstudentized', 'block_length': 3, 'hac_lags': 0}}):
            with self.assertRaises(ValueError):
                book_inference_grid(self.x, self.pairs, bad, repeats=99)
        with self.assertRaises(ValueError):
            book_inference_grid(self.x, self.pairs, self.methods, repeats=98)

    def test_benchmark_checks_whole_grid_and_reports_allocation_tradeoff(self):
        result = benchmark_book_grid(99, 1)
        self.assertTrue(result['equivalence_verified'])
        self.assertEqual(result['unique_books'], 12)
        self.assertEqual(result['contrasts'], 15)
        self.assertEqual(len(result['seconds_median']), 3)
        self.assertTrue(all(v > 0 for v in result['traced_peak_bytes'].values()))


if __name__ == '__main__':
    unittest.main()
