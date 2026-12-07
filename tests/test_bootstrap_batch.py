import unittest

import numpy as np

from digalpha.book_replay import same
from digalpha.bootstrap_reference import block_indices, paired_sharpe_intervals as scalar
from digalpha.statistics import _block_batches, paired_sharpe_intervals as batched
from digalpha.bootstrap_benchmark import benchmark_bootstrap


class BootstrapBatchTests(unittest.TestCase):
    def test_random_positions_exactly_match_frozen_order_across_batch_sizes(self):
        for n, length, seed in [(24, 1, 109), (117, 3, 23017), (119, 24, 109), (501, 12, 23)]:
            rng = np.random.default_rng(seed)
            expected = np.vstack([block_indices(n, length, rng) for _ in range(99)])
            for batch in (1, 7, 64):
                actual = np.vstack([p for _, p in _block_batches(n, length, 99, np.random.default_rng(seed), batch)])
                np.testing.assert_array_equal(actual, expected)

    def test_full_output_equivalence_including_noncontiguous_and_large_offsets(self):
        rng = np.random.default_rng(998)
        for n, k, block in [(24, 1, 1), (117, 15, 24), (501, 64, 6)]:
            a, b = rng.normal(.01, .04, (n, k)), rng.normal(.01, .04, (n, k))
            for x, y in [(a, b), (np.asfortranarray(a), np.asfortranarray(b)), (a[::-1], b[::-1]), (10000+a*.01, 10000+b*.01)]:
                same(scalar(x, y, repeats=99, block_length=block), batched(x, y, repeats=99, block_length=block), 'full bootstrap output')

    def test_degenerate_and_nonfinite_inputs_still_rejected(self):
        for method in (scalar, batched):
            for a in (np.zeros((24, 2)), np.full((24, 2), np.nan)):
                with self.assertRaises(ValueError):
                    method(a, np.ones((24, 2)), repeats=99)

    def test_engineering_benchmark_compares_results_without_speed_threshold(self):
        result = benchmark_bootstrap(months=36, contrasts=3, repetitions=99, trials=1)
        self.assertTrue(result['equivalence_verified'])
        self.assertLess(result['maximum_band_difference'], 1e-10)
        self.assertGreater(result['speedup'], 0)


if __name__ == '__main__':
    unittest.main()
