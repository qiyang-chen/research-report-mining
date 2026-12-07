import copy
from contextlib import redirect_stdout, redirect_stderr
import hashlib
from html import escape
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from digalpha.cli import main
from digalpha.doctor import inspect_store
from digalpha.library import build_library
from digalpha.network import network_policy
from digalpha.report import render_report, save_report, workflow_publication
from digalpha.research_feeds import FEEDS, MAX_RESPONSE, parse_feed, validate_entry
from digalpha.research_inbox import feed_history, poll_feed, research_inbox
from digalpha.snapshots import EXCLUDED, export_snapshot, restore_snapshot
from digalpha.storage import BoundedStore


def item(number=1, title='Momentum -- by Research Author', summary='Stock returns and volatility.', date=''):
    return '<item><title>'+escape(title)+'</title><link>http://www.nber.org/papers/w'+str(number)+'#fromrss</link><description>'+escape(summary)+'</description>'+('<pubDate>'+escape(date)+'</pubDate>' if date else '')+'</item>'


def rss(*items):
    return ('<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>'+''.join(items or [item()])+'</channel></rss>').encode()


class FeedParserTests(unittest.TestCase):
    def test_metadata_normalization_keeps_missing_date_unknown_and_formula_unreviewed(self):
        entry=parse_feed(rss(item(summary='<p>Stock returns</p><script>not a formula</script><p>and volatility.</p>')),'nber_ap')[0]
        self.assertEqual(entry['title'],'Momentum'); self.assertEqual(entry['authors'],'Research Author')
        self.assertEqual(entry['url'],'https://www.nber.org/papers/w1')
        self.assertEqual(entry['summary_excerpt'],'Stock returns and volatility.')
        self.assertIsNone(entry['published_utc']); self.assertEqual(entry['published_text'],'')
        self.assertEqual(entry['review']['status'],'unreviewed'); self.assertIsNone(entry['review']['formula'])
        self.assertFalse(entry['review']['data_requirements_confirmed'])
        self.assertEqual(entry['review']['matched_terms']['risk'],['volatility'])
        self.assertEqual(validate_entry(entry,'nber_ap'),entry)

    def test_summary_is_bounded_full_text_hash_retained_and_date_not_invented(self):
        summary='liquidity '+('a'*2000)
        entry=parse_feed(rss(item(summary=summary,date='Mon, 07 Dec 2026 10:00:00 -0500')),'nber_ap')[0]
        self.assertEqual(len(entry['summary_excerpt']),1800); self.assertTrue(entry['summary_truncated'])
        self.assertEqual(entry['summary_sha256'],hashlib.sha256(summary.encode()).hexdigest())
        self.assertEqual(entry['published_utc'],'2026-12-07T15:00:00+00:00')
        validate_entry(entry,'nber_ap')
        for field,value in [('summary_excerpt','short'),('published_utc',None),('market_scope','U.S. stocks verified')]:
            bad=copy.deepcopy(entry); bad[field]=value
            with self.subTest(field=field),self.assertRaises(ValueError): validate_entry(bad,'nber_ap')
        invalid=parse_feed(rss(item(date='not supplied correctly')),'nber_ap')[0]
        self.assertIsNone(invalid['published_utc'])

    def test_bad_xml_links_encoding_and_bounds_reject_without_execution(self):
        samples=[b'<!DOCTYPE rss [<!ENTITY x SYSTEM "file:///etc/passwd">]>'+rss(),
                 rss().decode().encode('utf-16'), b'x'*(MAX_RESPONSE+1), b'<rss>',
                 rss(item().replace('http://www.nber.org','https://attacker.invalid')),
                 rss(item().replace('<link>','<link>https://www.nber.org/papers/w2</link><link>')),
                 rss(item().replace('/papers/w1','/papers/../w1')),
                 rss(*[item(i) for i in range(101)])]
        for payload in samples:
            with self.subTest(payload_length=len(payload)),self.assertRaises(ValueError): parse_feed(payload,'nber_ap')
        with self.assertRaises(ValueError): parse_feed(rss(),'unregistered')

    def test_duplicates_collapse_only_if_metadata_matches_and_keywords_are_literal(self):
        self.assertEqual(len(parse_feed(rss(item(),item()),'nber_ap')),1)
        with self.assertRaisesRegex(ValueError,'Conflicting'): parse_feed(rss(item(),item(summary='changed')),'nber_ap')
        entry=parse_feed(rss(item(title='Betamax',summary='Research on macroeconomics')),'nber_ap')[0]
        self.assertEqual(entry['review']['priority'],'general_research')
        self.assertEqual(entry['review']['matched_terms'],{})

    def test_fed_official_url_and_authors(self):
        content='<item><title>Collateral and liquidity</title><author>Example Author</author><link>https://www.federalreserve.gov/econres/feds/example.htm</link><description>Liquidity</description></item>'
        entry=parse_feed(rss(content),'fed_feds')[0]
        self.assertEqual(entry['authors'],'Example Author'); validate_entry(entry,'fed_feds')
        with self.assertRaises(ValueError): parse_feed(rss(content),'nber_cf')


class ResearchInboxTests(unittest.TestCase):
    def setUp(self):
        temporary=tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        self.root=Path(temporary.name); self.store=BoundedStore(self.root/'research')

    def poll(self,payload=None,source='nber_ap',legacy=False):
        def publisher(store,record,**kwargs):
            if legacy: record={**record,'schema_version':1}; kwargs['json_only']=False
            return save_report(store,record,**kwargs)
        with patch('digalpha.research_inbox.request_bytes',return_value=payload or rss()) as network, \
                patch('digalpha.research_inbox.save_report',side_effect=publisher):
            result=poll_feed(self.store,source)
        network.assert_called_once_with(FEEDS[source]['url'],max_bytes=MAX_RESPONSE)
        return result

    def inventory(self):
        return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in self.store.root.iterdir() if p.is_file()}

    def test_repeat_poll_changes_no_files_and_inbox_is_offline(self):
        first=self.poll(); before=self.inventory()
        self.assertEqual(first['counts'],{'added':1,'revised':0,'unchanged':0,'left_latest_window':0})
        second=self.poll()
        self.assertEqual(second['status'],'unchanged'); self.assertEqual(second['new_files'],0)
        self.assertEqual(before,self.inventory())
        with patch('digalpha.research_inbox.request_bytes',side_effect=AssertionError('offline')):
            inbox=research_inbox(self.store)
        self.assertEqual(inbox['total_unique_papers'],1); self.assertEqual(inbox['network_calls'],0)
        self.assertEqual(inbox['llm_calls'],0); self.assertFalse(inbox['automatic_scheduling_enabled'])
        self.assertEqual(before,self.inventory())
        self.assertEqual(inspect_store(self.store.root)['status'],'healthy')

    def test_revision_hash_chain_and_window_exit_preserve_old_paper_and_report(self):
        first=self.poll(rss(item(1),item(2))); original=Path(first['json']).read_bytes()
        second=self.poll(rss(item(2,summary='New abstract on liquidity.')))
        record=json.loads(Path(second['json']).read_bytes())
        self.assertEqual(record['previous_reference']['sha256'],hashlib.sha256(original).hexdigest())
        self.assertEqual(second['counts'],{'added':0,'revised':1,'unchanged':0,'left_latest_window':1})
        self.assertEqual(original,Path(first['json']).read_bytes())
        inbox=research_inbox(self.store); self.assertEqual(inbox['total_unique_papers'],2)
        departed=next(r for r in inbox['entries'] if r['paper']['url'].endswith('w1'))
        self.assertFalse(departed['sources'][0]['in_latest_feed_window'])
        self.assertEqual(len(list(self.store.root.glob('feed-*.json'))),2)

    def test_cross_source_dedup_and_general_research_retention(self):
        self.poll(rss(item(),item(2,title='Macroeconomics',summary='General research')))
        self.poll(source='nber_cf')
        inbox=research_inbox(self.store)
        self.assertEqual(inbox['total_unique_papers'],2); self.assertEqual(inbox['factor_related_review_count'],1)
        self.assertEqual(len(inbox['entries'][0]['sources']),2)
        self.assertEqual(research_inbox(self.store,priority_only=True)['shown'],1)
        self.assertEqual(research_inbox(self.store,limit=1)['total_unique_papers'],2)

    def test_partial_publication_is_quarantined_and_blocks_further_writes(self):
        first=self.poll(legacy=True); second=self.poll(rss(item(summary='Revision')),legacy=True)
        Path(second['html']).unlink(); before=self.inventory()
        inbox=research_inbox(self.store)
        self.assertEqual(inbox['status'],'needs_attention'); self.assertEqual(inbox['total_unique_papers'],1)
        self.assertEqual(inbox['entries'][0]['sources'][0]['record']['file'],Path(first['json']).name)
        with self.assertRaisesRegex(ValueError,'Incomplete'): self.poll(rss(item(summary='Later revision')))
        self.assertEqual(before,self.inventory())
        self.assertEqual(inspect_store(self.store.root)['status'],'needs_attention')
        output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(self.store.root),'research-inbox']),2)
        archive=self.root/'partial.zip'; export_snapshot(self.store,archive)
        restored=restore_snapshot(archive,self.root/'partial-restored')
        self.assertEqual(restored['health']['status'],'needs_attention')

    def test_broken_previous_hash_rejected_by_reader_doctor_and_export(self):
        first=self.poll(); self.poll(rss(item(summary='Revision')))
        path=Path(first['json']); path.write_bytes(path.read_bytes()+b' ')
        with self.assertRaisesRegex(ValueError,'chain'): research_inbox(self.store)
        self.assertIn('research_feed_history_invalid',{x['issue'] for x in inspect_store(self.store.root)['issues']})
        with self.assertRaises(ValueError): export_snapshot(self.store,self.root/'bad.zip')

    def test_bad_counts_schema_and_order_are_rejected(self):
        result=self.poll(); path=Path(result['json']); original=path.read_bytes()
        for key,value in [('counts',{'added':99}),('window_ids',[{}]),('feed_id',{}),('previous_reference',[]),('upserts',[{}]),('sequence',2)]:
            bad=json.loads(original); bad[key]=value; path.write_text(json.dumps(bad),encoding='utf-8')
            with self.subTest(field=key),self.assertRaises(ValueError): research_inbox(self.store)
        path.write_bytes(original)
        self.assertEqual(inspect_store(self.store.root)['status'],'healthy')

    def test_budget_and_population_limits_preserve_existing_reports(self):
        self.poll(); before=self.inventory(); self.store.max_bytes=self.store.usage_bytes()+1
        with self.assertRaisesRegex(ValueError,'budget'): self.poll(rss(item(summary='Revision')))
        self.assertEqual(before,self.inventory())
        self.store.max_bytes=32*1024**2
        with patch('digalpha.research_inbox.MAX_PAPERS',1),self.assertRaisesRegex(ValueError,'1000'): self.poll(rss(item(),item(2)))
        with patch('digalpha.research_inbox.MAX_DELTAS',1),self.assertRaisesRegex(ValueError,'256'): self.poll(rss(item(summary='Revision')))
        self.assertEqual(before,self.inventory())

    def test_inbox_reads_only_feed_json_and_never_promotes_papers_to_factor_evidence(self):
        self.poll(); unrelated=save_report(self.store,{'kind':'unrelated','payload':'x'*10000})
        from digalpha.integrity import read_bounded_json
        with patch('digalpha.research_inbox.read_bounded_json',wraps=read_bounded_json) as reads:
            inbox=research_inbox(self.store)
        self.assertEqual(reads.call_count,1)
        self.assertNotEqual(reads.call_args.args[0],Path(unrelated['json']))
        self.assertEqual(inbox['read_stats']['bytes_read'],sum(p.stat().st_size for p in self.store.root.glob('feed-*.json')))
        library=build_library(self.store,{'sources':[],'factors':[]})
        self.assertEqual(library['evidence_count'],0)

    def test_snapshot_roundtrip_preserves_all_feed_metadata_and_hashes(self):
        self.poll(); self.poll(rss(item(summary='Revision'),item(2))); self.poll(source='nber_cf')
        before=research_inbox(self.store); archive=self.root/'snapshot.zip'
        export_snapshot(self.store,archive); result=restore_snapshot(archive,self.root/'restored')
        restored=BoundedStore(Path(result['destination']))
        self.assertEqual(result['health']['status'],'healthy')
        self.assertEqual(before,research_inbox(restored))
        self.assertEqual({k:v for k,v in self.inventory().items() if k not in EXCLUDED},
                         {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in restored.root.iterdir()})

    def test_empty_recent_window_keeps_prior_papers_and_reappearance_is_not_duplicated(self):
        self.poll(); empty=b'<rss><channel></channel></rss>'
        result=self.poll(empty)
        self.assertEqual(result['counts'],{'added':0,'revised':0,'unchanged':0,'left_latest_window':1})
        inbox=research_inbox(self.store); self.assertEqual(inbox['total_unique_papers'],1)
        self.assertFalse(inbox['entries'][0]['sources'][0]['in_latest_feed_window'])
        self.assertEqual(self.poll()['counts'],{'added':0,'revised':0,'unchanged':1,'left_latest_window':0})
        self.assertEqual(research_inbox(self.store)['total_unique_papers'],1)

    def test_older_network_response_cannot_replace_a_more_recent_observation(self):
        from datetime import datetime
        with patch('digalpha.research_inbox.datetime') as clock:
            clock.fromisoformat=datetime.fromisoformat
            clock.now.return_value=datetime.fromisoformat('2026-12-07T12:00:00+00:00')
            self.poll()
            before=self.inventory()
            clock.now.return_value=datetime.fromisoformat('2026-12-07T11:59:00+00:00')
            result=self.poll(rss(item(summary='Stale response')))
        self.assertEqual(result['status'],'stale_poll_ignored'); self.assertEqual(before,self.inventory())

    def test_html_escapes_untrusted_text_and_missing_date_is_visible(self):
        self.poll(rss(item(title='Momentum &lt;img src=x onerror=alert(1)&gt;')))
        page=render_report(research_inbox(self.store))
        self.assertNotIn('<img',page); self.assertIn('&lt;img',page)
        self.assertIn('源未提供，不以采集时间替代',page)
        self.assertIn('未自动提取公式',page)

    def test_cli_listing_does_not_create_store_and_poll_failure_is_audited(self):
        missing=self.root/'absent'; output=io.StringIO()
        with redirect_stdout(output): self.assertEqual(main(['--store',str(missing),'research-feeds']),0)
        self.assertFalse(missing.exists()); self.assertEqual(set(json.loads(output.getvalue())['feeds']),set(FEEDS))
        with redirect_stderr(io.StringIO()): self.assertEqual(main(['--store',str(missing),'research-inbox']),2)
        self.assertFalse(missing.exists())
        with patch('digalpha.research_inbox.request_bytes',side_effect=RuntimeError('Feed unavailable')),redirect_stdout(io.StringIO()):
            self.assertEqual(main(['--store',str(self.store.root),'research-poll','--feeds','nber_ap']),2)
        self.assertFalse(list(self.store.root.glob('run-*.json')))
        from digalpha.research_polling import read_poll_state
        self.assertEqual(read_poll_state(self.store.root)['feeds']['nber_ap']['total_failures'],1)
        self.assertEqual(research_inbox(self.store)['total_unique_papers'],0)

    def test_parent_network_denial_and_namespace_guards(self):
        with network_policy(False),self.assertRaisesRegex(ValueError,'forbidden'): poll_feed(self.store,'nber_ap')
        with self.assertRaises(ValueError): poll_feed(self.store,'https://arbitrary.invalid/')
        with self.assertRaises(ValueError): save_report(self.store,{'kind':'other'},namespace='feed')
        with workflow_publication({'implementation_sha256':'a'*64}),self.assertRaises(ValueError):
            save_report(self.store,{'kind':'research_feed_delta'},namespace='feed')
        self.assertFalse(list(self.store.root.iterdir()))


if __name__=='__main__': unittest.main()
