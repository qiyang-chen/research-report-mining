import unittest

import numpy as np

from digalpha.book_replay import same
from digalpha.studentized import _score, bartlett_variance, paired_studentized_intervals
from digalpha.studentized_reference import scalar_studentized_intervals
from digalpha.studentized_benchmark import benchmark_studentized


class StudentizedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(591)
        self.a = rng.normal(.003, .04, (117, 5))
        self.b = .5*self.a+rng.normal(.002, .03, self.a.shape)

    def test_bartlett_hand_example_and_direct_lag_identity(self):
        values = np.array([1., -2., 3., -2.])[None, :, None]
        self.assertEqual(bartlett_variance(values, 0)[0, 0], 4.5)
        self.assertEqual(bartlett_variance(values, 1)[0, 0], 1.)
        x = np.random.default_rng(44).normal(size=(3, 31, 7))
        x -= x.mean(axis=1, keepdims=True)
        for lag in (0, 1, 6, 12, 30):
            expected = (x*x).sum(axis=1)/31
            for k in range(1, lag+1):
                expected += 2*(1-k/(lag+1))*(x[:, k:]*x[:, :-k]).sum(axis=1)/31
            np.testing.assert_allclose(bartlett_variance(x, lag), expected, rtol=1e-12, atol=1e-14)
            self.assertTrue((bartlett_variance(x, lag) >= 0).all())

    def test_influence_is_weighted_functional_derivative(self):
        a = self.a[:32]
        estimate, score = _score(a[None])
        np.testing.assert_allclose(estimate[0], np.sqrt(12)*a.mean(axis=0)/a.std(axis=0, ddof=1))
        for i in (0, 8, 31):
            def perturbed(eps):
                weights = np.full(32, (1-eps)/32); weights[i] += eps
                mu = weights@a
                variance = weights@((a-mu)**2)
                return np.sqrt(12*31/32)*mu/np.sqrt(variance)
            numerical = (perturbed(1e-6)-perturbed(-1e-6))/(2e-6)
            np.testing.assert_allclose(score[0, i], numerical, rtol=1e-7, atol=2e-9)
        np.testing.assert_allclose(score.mean(axis=1), 0, atol=1e-14)

    def test_full_scalar_batch_equivalence_layouts_and_offsets(self):
        for a, b, block, lag in [(self.a[:24, :1], self.b[:24, :1], 1, 0),
                (np.asfortranarray(self.a), np.asfortranarray(self.b), 12, 6),
                (self.a[::-1], self.b[::-1], 24, 12), (self.a+10000, self.b+10000, 6, 6)]:
            fast = paired_studentized_intervals(a, b, repeats=99, block_length=block, hac_lags=lag)
            reference = scalar_studentized_intervals(a, b, repeats=99, block_length=block, hac_lags=lag)
            same(fast, reference, 'all studentized output fields')

    def test_positive_scale_invariance_and_swap_interval_symmetry(self):
        original = paired_studentized_intervals(self.a, self.b, repeats=99)
        same(original, paired_studentized_intervals(3*self.a, 7*self.b, repeats=99), 'scale invariant')
        reverse = paired_studentized_intervals(self.b, self.a, repeats=99)
        np.testing.assert_allclose(original['standard_errors'], reverse['standard_errors'], rtol=1e-12)
        for left, right in zip(original['bands'], reverse['bands']):
            self.assertAlmostEqual(left['difference'], -right['difference'])
            for field in ('pointwise', 'simultaneous'):
                self.assertAlmostEqual(left[field+'_low_95'], -right[field+'_high_95'])
                self.assertAlmostEqual(left[field+'_high_95'], -right[field+'_low_95'])

    def test_rejects_degenerate_contrasts_nonfinite_and_resource_errors(self):
        with self.assertRaisesRegex(ValueError, 'paired influence'):
            paired_studentized_intervals(self.a, self.a, repeats=99)
        with self.assertRaisesRegex(ValueError, 'return variance'):
            paired_studentized_intervals(np.ones_like(self.a), self.b, repeats=99)
        bad = self.a.copy(); bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            paired_studentized_intervals(bad, self.b)
        for kwargs in [{'repeats': True}, {'repeats': 98}, {'block_length': 118}, {'hac_lags': -1}, {'hac_lags': 49}]:
            with self.assertRaises(ValueError):
                paired_studentized_intervals(self.a, self.b, **kwargs)

    def test_benchmark_compares_equivalent_methods_and_discloses_added_cost(self):
        result = benchmark_studentized(99, 1)
        self.assertTrue(result['equivalence_verified'])
        self.assertLess(result['maximum_band_difference'], 1e-10)
        self.assertEqual(set(result['seconds_median']), {'scalar_studentized', 'batched_studentized', 'legacy_unstudentized_b12'})
        self.assertTrue(all(v > 0 for v in result['traced_peak_bytes'].values()))


if __name__ == '__main__':
    unittest.main()
