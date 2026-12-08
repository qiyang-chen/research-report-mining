from types import SimpleNamespace
import unittest
import numpy as np
from tools.check_china_vwap_gaps import summarize_gaps


class NativeGapTests(unittest.TestCase):
    def fixture(self):
        dates=[{'signal':'2020-01-01','entry':'2020-01-02','exit':'2020-01-06'}]
        inputs=SimpleNamespace(dates=dates,symbols=['SH600000','SH600001'],eligible=np.ones((1,2),bool),
            features=np.ones((1,2,4)),forward=np.array([[np.nan,.01]]),
            contexts={'size':np.ones((1,2)),'industry':np.ones((1,2)),'restricted':np.zeros((1,2))})
        return inputs,['2020-01-02','2020-01-03','2020-01-06'],np.full((3,2),10.),np.array([[np.nan,0.],[.01,.01],[0.,0.]])

    def test_separates_path_gap_from_endpoint_gap_without_filling_or_filtering(self):
        inputs,labels,p,r=self.fixture();original=r.copy()
        result=summarize_gaps(inputs,labels,p,r)
        self.assertEqual(result['counts']['both_endpoints_present_but_daily_path_missing'],1)
        self.assertEqual(result['counts']['missing_return_with_two_quotes'],1)
        self.assertEqual(result['periods'][0]['common_names'],2)
        self.assertFalse(result['automatic_fill_allowed']);np.testing.assert_array_equal(r,original)
        p[0,0]=np.nan;result=summarize_gaps(inputs,labels,p,r)
        self.assertEqual(result['counts']['missing_entry_quote'],1)
        self.assertEqual(result['counts']['both_endpoints_present_but_daily_path_missing'],0)
        self.assertEqual(result['counts']['missing_return_with_two_quotes'],0)

    def test_unexplained_gaps_or_misaligned_dates_are_errors(self):
        inputs,labels,p,r=self.fixture()
        with self.assertRaisesRegex(ValueError,'chronological'):summarize_gaps(inputs,labels[::-1],p,r)
        with self.assertRaisesRegex(ValueError,'aligned'):summarize_gaps(inputs,labels,p[:1],r)
        r[0,0]=0
        with self.assertRaisesRegex(ValueError,'Unexplained'):summarize_gaps(inputs,labels,p,r)


if __name__=='__main__':unittest.main()
