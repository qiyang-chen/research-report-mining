import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import pandas as pd
import test_china_quote_contract as fixtures
from digalpha.china_data import _series,_context
from tools.check_china_quote_reference import rounded_reference_factor,check_reference


class ReferenceMathTests(unittest.TestCase):
    def test_cent_rounding_explains_known_factor_gap_without_using_holder_cash(self):
        result=rounded_reference_factor(46.1,1.0642893423024986)
        self.assertEqual(result['rounded_ex_price'],43.32)
        self.assertAlmostEqual(result['factor_after_cent_rounding'],1.0641735918337374,places=9)
        self.assertNotAlmostEqual(result['factor_after_cent_rounding'],46.1/(46.1-3),places=4)
        result=rounded_reference_factor(15.21,1.0491900706111337)
        self.assertEqual(result['rounded_ex_price'],14.5)
        self.assertAlmostEqual(result['factor_after_cent_rounding'],1.0489655172560872,places=9)

    def test_rounding_has_explicit_invalid_input_and_nonpositive_result_guards(self):
        for a,b in [(0,1),(1,0),(float('inf'),1),(1,float('nan')),(.001,1)]:
            with self.assertRaises(ValueError): rounded_reference_factor(a,b)


class ReferenceSourceTests(unittest.TestCase):
    def test_bounded_local_reference_fixture_counts_splits_and_rejects_duplicate_dates(self):
        helper=fixtures.QuoteSourceTests();helper.setUp();self.addCleanup(helper.doCleanups)
        source,context,labels=helper.source();root=helper.root/'reference-data'
        for name in ('prices/ricequant_daily_none.parquet','corporate_actions/ex_factor.parquet','corporate_actions/split.parquet'):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'PAR1-fixture')
        with zipfile.ZipFile(source) as z:
            close=_series(z,'SH600000','close',len(labels))[0];factor=_series(z,'SH600000','factor',len(labels))[0]
        units=np.where(np.arange(len(labels))<70,2.,1.);raw=close/factor*units
        prices,_=_context(context/fixtures.PRICE_FILE,labels,['SH600000']);returns,_=_context(context/fixtures.RETURN_FILE,labels,['SH600000'])
        g=(1+returns[69,0])/(prices[70,0]/prices[69,0])
        frames=[pd.DataFrame({'order_book_id':['600000.XSHG']*len(labels),'date':labels,'close':raw,'low':raw*.99,'high':raw*1.01}),
                pd.DataFrame({'order_book_id':['600000.XSHG'],'ex_date':[labels[70]],'ex_factor':[g]}),
                pd.DataFrame({'order_book_id':['600000.XSHG'],'ex_dividend_date':[labels[70]],'split_coefficient_to':[2.],'split_coefficient_from':[1.]})]
        reader=SimpleNamespace(ParquetFile=lambda p:SimpleNamespace(count=lambda:len(labels)))
        with patch.dict(sys.modules,{'fastparquet':reader}),patch('tools.check_china_quote_reference.pd.read_parquet',side_effect=[f.copy() for f in frames]):
            report=check_reference(source,context,root)
        self.assertEqual(report['counts']['split_pairs'],1)
        self.assertEqual(report['counts']['split_unit_agreements_1e_3'],1)
        self.assertEqual(report['counts']['factor_difference_gt_1e_3'],0)
        self.assertFalse(report['price_repair_applied']);json.dumps(report,allow_nan=False)
        frames[0]=pd.concat([frames[0],frames[0].iloc[:1]],ignore_index=True)
        with patch.dict(sys.modules,{'fastparquet':reader}),patch('tools.check_china_quote_reference.pd.read_parquet',side_effect=frames):
            with self.assertRaisesRegex(ValueError,'Duplicate'):check_reference(source,context,root)


if __name__=='__main__':unittest.main()
