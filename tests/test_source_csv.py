import io
import unittest
import zipfile
from unittest.mock import patch

import numpy as np
import pandas as pd

from digalpha.industry import fetch_industry_panel, parse_industry_zip
from digalpha.source_csv import bounded_lines, numeric_block


class SourceCsvTests(unittest.TestCase):
    def parse(self, lines, **kwargs):
        return numeric_block(iter(lines), ('A', 'B'), key_width=8, first_key='20000101', last_key='20001231', **kwargs)

    def archive(self, count=49, malformed=None):
        header = ',' + ','.join('industry' + str(i) for i in range(count))
        rows = [d + ',' + ','.join(str(x) for x in np.arange(count) / 10) for d in ('20000103', '20000104')]
        if malformed is not None:
            rows[1] = malformed
        text = 'notes\nAverage Value Weighted Returns -- Daily\n' + header + '\n' + '\n'.join(rows)
        text += '\n\nAverage Equal Weighted Returns -- Daily\n' + header + '\n20000103,' + ','.join(['99'] * count)
        output = io.BytesIO()
        with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
            archive.writestr('test.csv', text)
        return output.getvalue()

    def test_chunks_match_independent_whole_csv_parse_and_exact_slice(self):
        dates = pd.bdate_range('1999-12-20', periods=40)
        rows = [d.strftime('%Y%m%d') + ',' + str(i / 7) + ',' + str(-i / 9) for i, d in enumerate(dates)]
        expected = pd.read_csv(io.StringIO(',A,B\n' + '\n'.join(rows)), index_col=0)
        expected.index = pd.to_datetime(expected.index.astype(str), format='%Y%m%d')
        expected = expected.loc['2000-01-01':] / 100
        pd.testing.assert_frame_equal(self.parse(rows, chunk_rows=3), expected)

    def test_copy_on_write_does_not_change_percentage_conversion(self):
        with pd.option_context('mode.copy_on_write', True):
            actual = self.parse(['20000103,1,2', '20000104,-3,-4'], chunk_rows=1)
        np.testing.assert_array_equal(actual.to_numpy(), [[0.01, 0.02], [-0.03, -0.04]])

    def test_duplicate_across_chunks_or_outside_slice_is_rejected(self):
        for rows in (['20000103,1,2', '20000103,3,4'], ['19990101,1,2', '19990101,2,3', '20000103,1,2']):
            with self.assertRaisesRegex(ValueError, 'ordered and unique'):
                self.parse(rows, chunk_rows=1)

    def test_bad_numeric_date_column_count_and_trailing_junk_fail(self):
        for rows in (['20000103,1,2', '20000104,3'], ['20000103,1,2,3'], ['20001303,1,2'],
                     ['20000103,1,2junk'], ['20000103,1,2', 'bad-date,2,3']):
            with self.assertRaises(ValueError):
                self.parse(rows)

    def test_empty_block_and_cell_budget_are_explicit(self):
        with self.assertRaisesRegex(ValueError, 'empty'):
            self.parse(['19990101,1,2', '', '20000103,1,2'])
        with self.assertRaisesRegex(ValueError, 'cell limit'):
            self.parse(['20000103,1,2', '20000104,3,4'], max_cells=3)

    def test_header_names_and_separator_are_not_silently_repaired(self):
        for names in (('A', 'A'), ('A', '')):
            with self.assertRaisesRegex(ValueError, 'nonblank and unique'):
                numeric_block(iter(['20000103,1,2']), names, key_width=8, first_key='20000101', last_key='20001231')
        with self.assertRaisesRegex(ValueError, 'missing separator'):
            self.parse(['20000103,1,2', 'Average Equal Weighted Returns -- Daily'])

    def test_member_and_line_limits_apply_before_numeric_selection(self):
        for payload, budget in ((b'x' * (64 * 1024 + 1), 100000), (b'abc\nabc\n', 5)):
            with self.assertRaisesRegex(ValueError, 'byte limit'):
                list(bounded_lines(io.BytesIO(payload), max_bytes=budget))

    def test_49_industry_archive_keeps_only_value_weighted_section(self):
        actual = parse_industry_zip(self.archive(), start='2000-01-01', portfolio_count=49)
        self.assertEqual(actual.shape, (2, 49))
        np.testing.assert_allclose(actual.iloc[0], np.arange(49) / 1000)
        with self.assertRaisesRegex(ValueError, 'portfolio count'):
            parse_industry_zip(self.archive(), start='2000-01-01')

    def test_invalid_request_rejected_before_network(self):
        with patch('digalpha.industry.request_bytes') as request:
            for options in ({'portfolio_count': 48}, {'start':'2001-01-01','end':'2000-01-01'},
                            {'start':'2000-01-01T01:00:00'}, {'start':'2000-01-01T00:00:00Z'}):
                with self.assertRaises(ValueError):
                    fetch_industry_panel(**options)
            request.assert_not_called()


if __name__ == '__main__':
    unittest.main()
