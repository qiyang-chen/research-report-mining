import dataclasses
import io
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.data import panel_fingerprint, prefix_panel, synthetic_panel
from digalpha.industry import fetch_industry_panel
from digalpha.path_signals import path_measures
from digalpha.return_source import NativeReturns
from digalpha.return_precision import benchmark_return_access, inspect_return_precision


class NativeReturnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = synthetic_panel(756, 12, 51)
        rng = np.random.default_rng(46)
        cls.raw = pd.DataFrame(rng.choice([-.03, -.02, -.01, 0, .01, .02, .03], cls.base.close.shape),
                               index=cls.base.close.index, columns=cls.base.close.columns)
        close = (1 + cls.raw).cumprod() * 100
        cls.bound = dataclasses.replace(cls.base, close=close, native_returns=NativeReturns.bind(close, cls.raw)).validate()

    def test_exact_source_values_are_preserved_with_first_return_rebased(self):
        actual = self.bound.returns
        self.assertTrue(actual.iloc[0].isna().all())
        pd.testing.assert_frame_equal(actual.iloc[1:], self.raw.iloc[1:], check_exact=True)
        self.assertGreater(np.count_nonzero(self.bound.close.pct_change(fill_method=None).iloc[1:].to_numpy() != self.raw.iloc[1:].to_numpy()), 0)
        self.assertEqual(self.bound.native_returns.describe()['native_bytes_in_memory'], 8 * self.raw.size)

    def test_read_and_original_source_mutations_do_not_pollute_snapshot(self):
        raw = self.raw.copy(); native = NativeReturns.bind(self.bound.close, raw)
        raw.iloc[100, 0] = .9
        first = native.read(self.bound.close); first.iloc[100, 0] = .8
        first.rename(columns={first.columns[0]:'changed'}, inplace=True)
        second = native.read(self.bound.close)
        self.assertEqual(second.iloc[100, 0], self.raw.iloc[100, 0])
        self.assertEqual(second.columns[0], self.raw.columns[0])
        self.assertIsInstance(native._payload, bytes)

    def test_inplace_price_changes_and_replacements_cannot_reuse_stale_returns(self):
        for inplace in (True, False):
            changed = dataclasses.replace(self.bound, close=self.bound.close.copy())
            if inplace:
                changed.close.iloc[500, 0] *= 1.01
            else:
                changed.close = changed.close * 2
            with self.subTest(inplace=inplace), self.assertRaisesRegex(ValueError, 'no longer match'):
                _ = changed.returns
            with self.assertRaisesRegex(ValueError, 'no longer match'):
                changed.validate()
            derived = dataclasses.replace(changed, native_returns=None).validate()
            pd.testing.assert_frame_equal(derived.returns, changed.close.pct_change(fill_method=None))

    def test_date_and_symbol_changes_are_detected_even_with_identical_values(self):
        for changed in (self.bound.close.rename(columns={self.bound.close.columns[0]: 'other'}),
                        self.bound.close.set_axis(self.bound.close.index + pd.Timedelta(days=1))):
            with self.assertRaisesRegex(ValueError, 'no longer match'):
                self.bound.native_returns.read(changed)

    def test_prefix_preserves_source_and_rebases_only_the_original_first_observation(self):
        p = prefix_panel(self.bound, 500).validate()
        pd.testing.assert_frame_equal(p.returns, self.bound.returns.iloc[:500], check_exact=True)
        self.assertEqual(p.native_returns.describe()['native_bytes_in_memory'], 8 * 500 * 12)
        self.assertNotEqual(p.native_returns.values_sha256, self.bound.native_returns.values_sha256)
        original = self.bound.close.copy()
        original.iloc[600, 0] *= 1.01
        with self.assertRaisesRegex(ValueError, 'no longer match'):
            prefix_panel(dataclasses.replace(self.bound, close=original), 500)

    def test_rebinding_consistent_future_data_cannot_change_past_signals(self):
        raw = self.raw.copy(); raw.iloc[550:] += .001
        prices = (1 + raw).cumprod() * 100
        changed = dataclasses.replace(self.bound, close=prices, native_returns=NativeReturns.bind(prices, raw)).validate()
        old, _ = path_measures(self.bound); new, _ = path_measures(changed)
        last_old = self.raw.index[549].to_period('M') - 1
        for name in old:
            pd.testing.assert_frame_equal(old[name].loc[:last_old], new[name].loc[:last_old], check_exact=True)

    def test_bad_native_sources_and_false_bindings_are_rejected(self):
        cases = [self.raw.rename(columns={self.raw.columns[0]:'bad'}), self.raw * 100]
        for value in (np.nan, np.inf, -1):
            bad = self.raw.copy(); bad.iloc[100, 0] = value; cases.append(bad)
        for raw in cases:
            with self.subTest(value=raw.iloc[100,0]), self.assertRaises(ValueError):
                NativeReturns.bind(self.bound.close, raw)

    def test_fingerprint_distinguishes_return_basis_and_same_values_across_layout(self):
        derived = dataclasses.replace(self.bound, native_returns=None)
        self.assertNotEqual(panel_fingerprint(self.bound), panel_fingerprint(derived))
        close = pd.DataFrame(np.array(self.bound.close, order='C'), index=self.bound.close.index, columns=self.bound.close.columns, copy=False)
        pd.testing.assert_frame_equal(self.bound.native_returns.read(close), self.bound.returns, check_exact=True)
        for order in ('C','F'):
            values=np.array(self.bound.close.to_numpy(),order=order,copy=True)
            frame=pd.DataFrame(values,index=self.bound.close.index,columns=self.bound.close.columns,copy=False)
            binding=NativeReturns.bind(frame,self.raw)
            self.assertEqual(binding._price_order,order)
            pd.testing.assert_frame_equal(binding.read(close), self.bound.returns, check_exact=True)

    def test_precision_diagnostic_and_access_benchmark_keep_only_summaries(self):
        record = inspect_return_precision(self.bound)
        self.assertGreater(record['exactly_changed_daily_cells'], 0)
        self.assertIsNone(record['path_comparison']['idmag_score_tolerance'])
        self.assertGreater(record['path_comparison']['maximum_measure_difference']['idmag'], 1e-14)
        result = benchmark_return_access(756, 20, repeats=1, reads_per_trial=2)
        self.assertFalse(result['raw_data_retained'])
        self.assertEqual(result['fixture']['source_return_bytes_already_resident'], 756 * 20 * 8)
        self.assertTrue(all(x > 0 for x in result['median_seconds_per_read'].values()))

    def test_official_adapter_source_and_legacy_modes_are_explicit_and_bounded(self):
        raw = self.raw.iloc[:10].copy()
        raw.columns = ['I'+str(j) for j in range(12)]
        lines = [d.strftime('%Y%m%d') + ',' + ','.join(f'{v*100:.2f}' for v in row) for d, row in raw.iterrows()]
        body = 'notes\nAverage Value Weighted Returns -- Daily\n,' + ','.join(raw.columns) + '\n' + '\n'.join(lines) + '\n\n'
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('industry.csv', body)
        with patch('digalpha.industry.request_bytes', return_value=blob.getvalue()) as request:
            native, meta = fetch_industry_panel()
            legacy, oldmeta = fetch_industry_panel(return_basis='price')
            with self.assertRaises(ValueError):
                fetch_industry_panel(return_basis='arbitrary_rounding')
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args.kwargs['max_bytes'], 2 * 1024**2)
        pd.testing.assert_frame_equal(native.returns.iloc[1:], raw.iloc[1:], check_exact=True, check_names=False, check_freq=False)
        self.assertIsNone(legacy.native_returns)
        self.assertEqual(meta['return_representation']['basis'], 'parsed_source_daily_returns')
        self.assertEqual(oldmeta['return_representation']['basis'], 'price_pct_change')
        pd.testing.assert_frame_equal(native.close, legacy.close, check_exact=True)


if __name__ == '__main__':
    unittest.main()
