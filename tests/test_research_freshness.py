from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.cli import main
from digalpha.research_feeds import FEEDS
from digalpha.research_polling import polling_status
from digalpha.research_budget import STATE_NAME


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup); self.root=Path(temp.name)
        self.now=datetime(2026,12,7,12,tzinfo=timezone.utc)

    def state(self,ages):
        feeds={}
        for key,minutes in ages.items():
            stamp=(self.now-timedelta(minutes=minutes)).isoformat()
            feeds[key]={'last_check_utc':stamp,'last_success_utc':stamp,'last_status':'unchanged','network_attempted':True,
                        'consecutive_failures':0,'total_failures':0,'last_error':None,'last_failure_utc':None}
        record={'kind':'research_poll_status','schema_version':1,'updated_utc':self.now.isoformat(),'feeds':feeds}
        self.save(record); return record

    def save(self,record): (self.root/STATE_NAME).write_text(json.dumps(record),encoding='utf-8')

    def test_all_sources_required_but_explicit_subset_supported(self):
        self.state({'nber_ap':1})
        self.assertEqual(polling_status(self.root,now=self.now)['status'],'incomplete')
        self.assertEqual(polling_status(self.root,now=self.now,selected=['nber_ap'])['status'],'ready')

    def test_old_success_not_masked_by_new_overall_timestamp_or_other_sources(self):
        self.state({key:(10000000 if key=='nber_ap' else 1) for key in FEEDS})
        result=polling_status(self.root,now=self.now)
        self.assertEqual(result['status'],'stale'); self.assertEqual(result['freshness']['nber_ap']['status'],'stale')

    def test_success_boundary_and_unchanged_feed_are_fresh(self):
        self.state({key:75 for key in FEEDS})
        self.assertEqual(polling_status(self.root,now=self.now)['status'],'ready')
        self.assertEqual(polling_status(self.root,now=self.now+timedelta(seconds=1))['status'],'stale')

    def test_failure_after_success_and_never_succeeded(self):
        state=self.state({key:1 for key in FEEDS}); e=state['feeds']['nber_ap']
        e.update(last_status='failed',last_error='offline',consecutive_failures=1,total_failures=1)
        self.save(state); self.assertEqual(polling_status(self.root,now=self.now)['status'],'needs_attention')
        e.update(last_status='stale_poll_ignored',last_success_utc=None,consecutive_failures=0)
        self.save(state); self.assertEqual(polling_status(self.root,now=self.now)['status'],'incomplete')

    def test_future_timestamp_beyond_clock_tolerance_is_not_fresh(self):
        self.state({key:-6 for key in FEEDS})
        self.assertEqual(polling_status(self.root,now=self.now)['status'],'needs_attention')
        state=self.state({key:1 for key in FEEDS}); state['updated_utc']=(self.now+timedelta(minutes=6)).isoformat()
        self.save(state); self.assertEqual(polling_status(self.root,now=self.now)['status'],'needs_attention')

    def test_invalid_threshold_selection_and_naive_clock_rejected(self):
        for kwargs in ({'selected':[]},{'selected':['nber_ap']*2},{'selected':['unknown']},
                       {'max_age_minutes':True},{'max_age_minutes':0},{'max_age_minutes':10081},{'now':datetime(2026,1,1)}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError): polling_status(self.root,**kwargs)

    def test_cli_attention_exit_is_readonly_without_network(self):
        self.state({'nber_ap':10000000}); before=(self.root/STATE_NAME).read_bytes(); output=io.StringIO()
        with patch('digalpha.network.build_opener',side_effect=AssertionError('offline')),redirect_stdout(output):
            code=main(['--store',str(self.root),'research-status'])
        self.assertEqual(code,2); self.assertEqual(json.loads(output.getvalue())['status'],'stale')
        self.assertEqual((self.root/STATE_NAME).read_bytes(),before); self.assertEqual(len(list(self.root.iterdir())),1)


if __name__=='__main__': unittest.main()
