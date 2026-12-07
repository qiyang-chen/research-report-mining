import unittest
from fractions import Fraction

import numpy as np

from digalpha.path_benchmark import benchmark_path_calculation, permutation_check
from digalpha.path_signals import magnitude_id


class PathArithmeticTests(unittest.TestCase):
    def test_integer_result_matches_exact_fraction_oracle_with_ties_and_missing_days(self):
        rng = np.random.default_rng(18)
        values = rng.choice([-.02, -.01, 0, .01, .02, np.nan], (31, 8))
        values[:, 0] = np.nan; values[:, 1] = 0
        direction = np.array([1, 0, -1, 1, 0, 1, -1, 1])
        actual = magnitude_id(values, direction)
        for j, sign in enumerate(direction):
            x = values[:, j][np.isfinite(values[:, j])]
            if not len(x):
                self.assertTrue(np.isnan(actual[j])); continue
            numerator = 0
            for value in x:
                magnitude = abs(value)
                less = int(np.count_nonzero(abs(x) < magnitude))
                at_most = int(np.count_nonzero(abs(x) <= magnitude))
                quintile = min(4, 5 * (less + at_most) // (2 * len(x)))
                numerator += int(np.sign(value)) * (5 - quintile)
            expected = float(Fraction(-int(sign) * numerator, 15 * len(x)))
            self.assertEqual(actual[j], expected)

    def test_identical_observations_are_exactly_invariant_to_order(self):
        check = permutation_check()
        self.assertGreater(check['old_distinct_float_values'], 1)
        self.assertGreater(check['old_value_range'], 0)
        self.assertEqual(check['new_distinct_float_values'], 1)
        self.assertEqual(check['new_value_range'], 0)

    def test_column_permutation_and_memory_order_preserve_values(self):
        rng = np.random.default_rng(41)
        values = rng.choice([-.03, -.01, 0, .01, .03, np.nan], (252, 24))
        direction = rng.choice([-1, 0, 1], 24)
        expected = magnitude_id(values, direction)
        np.testing.assert_array_equal(expected, magnitude_id(np.asfortranarray(values), direction))
        indices = rng.permutation(24)
        np.testing.assert_array_equal(expected[indices], magnitude_id(values[:, indices], direction[indices]))
        np.testing.assert_array_equal(expected, magnitude_id(values[::-1], direction))

    def test_bad_window_shapes_infinities_and_directions_fail(self):
        for values, direction in [(np.ones(20), [1]), (np.ones((20, 2)), [1]),
                                  (np.full((20, 2), np.inf), [1, 1]), (np.ones((20, 2)), [1, .5])]:
            with self.subTest(shape=np.shape(values)), self.assertRaises(ValueError):
                magnitude_id(values, direction)

    def test_small_benchmark_checks_all_outputs_and_separates_tie_revision(self):
        record = benchmark_path_calculation(756, 20, 1)
        comparison = record['comparison']
        self.assertEqual(comparison['months_omitted_with_fewer_than_ten_common_assets'], 0)
        for name, difference in comparison['maximum_measure_difference'].items():
            self.assertLessEqual(difference, 1e-14)
            if name != 'idmag':
                self.assertEqual(difference, 0)
        for name, detail in comparison['portfolio_differences'].items():
            if name != 'fip_idmag_tilt':
                self.assertEqual(detail['changed_months'], 0)
        self.assertTrue(all(value > 0 for value in record['median_seconds'].values()))
        self.assertFalse(record['raw_data_retained'])


if __name__ == '__main__':
    unittest.main()
