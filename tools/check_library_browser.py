"""Optional local Edge smoke check; uses an already installed websocket-client.

No browser or Python package is installed. The temporary profile is isolated and
removed on exit. This is not imported by the NumPy/pandas research engine.
"""

import argparse
import base64
import json
import subprocess
import tempfile
import time
from pathlib import Path


def check(page, screenshot=None):
    import websocket
    page = page.resolve()
    record_path = page.with_suffix('.json')
    if record_path.stat().st_size > 2 * 1024**2:
        raise ValueError('Expected a bounded library JSON beside the HTML.')
    record = json.loads(record_path.read_text(encoding='utf-8'))
    if record['kind'] not in {'factor_evidence_library', 'offline_book_replay', 'size_momentum_study'}:
        raise ValueError('Choose a factor library, offline book replay or size-momentum report.')
    edge = Path(r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
    if not edge.is_file():
        raise RuntimeError('This optional smoke helper requires an existing Windows Edge installation.')
    with tempfile.TemporaryDirectory(prefix='digalpha-ui-', ignore_cleanup_errors=True) as directory:
        profile = Path(directory).resolve()
        if profile.parent != Path(tempfile.gettempdir()).resolve() or not profile.name.startswith('digalpha-ui-'):
            raise RuntimeError('Temporary profile escaped its expected directory.')
        proc = subprocess.Popen([str(edge), '--headless=new', '--disable-gpu', '--disable-background-networking',
                                 '--disable-extensions', '--no-first-run', '--remote-debugging-port=0',
                                 '--remote-allow-origins=*', '--user-data-dir='+str(profile), 'about:blank'],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        ws = None
        try:
            for _ in range(100):
                if (profile/'DevToolsActivePort').exists():
                    break
                if proc.poll() is not None:
                    raise RuntimeError('Browser exited before DevTools was ready.')
                time.sleep(0.1)
            port, endpoint = (profile/'DevToolsActivePort').read_text().splitlines()[:2]
            ws = websocket.create_connection('ws://127.0.0.1:'+port+endpoint, timeout=15)
            serial = 0

            def call(method, params=None, session=None):
                nonlocal serial
                serial += 1
                message = {'id':serial, 'method':method, 'params':params or {}}
                if session:
                    message['sessionId'] = session
                ws.send(json.dumps(message))
                while True:
                    reply = json.loads(ws.recv())
                    if reply.get('id') == serial:
                        if 'error' in reply:
                            raise RuntimeError(reply['error'])
                        return reply.get('result', {})

            # Reuse the initial blank page when available.
            pages = [item for item in call('Target.getTargets')['targetInfos']
                     if item.get('type') == 'page' and item.get('url') == 'about:blank']
            target = pages[0]['targetId'] if pages else call('Target.createTarget', {'url':'about:blank'})['targetId']
            session = call('Target.attachToTarget', {'targetId':target, 'flatten':True})['sessionId']
            call('Page.enable', session=session)
            call('Emulation.setDeviceMetricsOverride', {'width':1440,'height':1100,'deviceScaleFactor':1,'mobile':False}, session)
            render_mode = 'file_navigation'
            try:
                call('Page.navigate', {'url':page.as_uri()}, session)
            except websocket.WebSocketTimeoutException:
                # Inspect/use the same live renderer after a navigation timeout;
                # do not claim a successful file load or restart on observation alone.
                call('Page.stopLoading', session=session)
                frame_id = call('Page.getFrameTree', session=session)['frameTree']['frame']['id']
                if page.stat().st_size > 2 * 1024**2:
                    raise ValueError('Expected bounded HTML content.')
                call('Page.setDocumentContent', {'frameId':frame_id, 'html':page.read_text(encoding='utf-8')}, session)
                render_mode = 'exact_html_content_after_file_navigation_timeout'

            def js(expression):
                result = call('Runtime.evaluate', {'expression':expression,'returnByValue':True}, session)
                if 'exceptionDetails' in result:
                    raise RuntimeError(result['exceptionDetails'])
                return result['result'].get('value')

            def visible():
                return js('document.querySelectorAll(".library-entry:not([hidden])").length')

            if record['kind'] == 'factor_evidence_library':
                for _ in range(50):
                    if js('document.readyState==="complete"&&Boolean(document.getElementById("library-count"))'):
                        break
                    time.sleep(0.1)
                checks = {'render_mode':render_mode, 'all_entries':visible()}
                assert checks['all_entries'] == record['entry_count']
                js('document.getElementById("library-query").value="__nonexistent_fixture_term__";document.getElementById("library-query").dispatchEvent(new Event("input"))')
                checks['no_match'] = visible()
                assert checks['no_match'] == 0
                js('document.getElementById("library-query").value="";document.getElementById("library-query").dispatchEvent(new Event("input"));document.getElementById("library-failures").checked=true;document.getElementById("library-failures").dispatchEvent(new Event("change"))')
                checks['failed_entries'] = visible()
                assert checks['failed_entries'] == sum(any(e['outcome'].startswith('failed_') for e in row['evidence']) for row in record['entries'])
                checks['scope_counts'] = {}
                for scope, expected in record['namespace_counts'].items():
                    js('document.getElementById("library-failures").checked=false;document.getElementById("library-failures").dispatchEvent(new Event("change"));document.getElementById("library-scope").value='+json.dumps(scope)+';document.getElementById("library-scope").dispatchEvent(new Event("change"))')
                    checks['scope_counts'][scope] = visible()
                    assert checks['scope_counts'][scope] == expected
                if js("Boolean(Array.from(document.links).find(a=>a.hash.startsWith('#entry-')))"):
                    js("Array.from(document.links).find(a=>a.hash.startsWith('#entry-')).click()")
                    for _ in range(20):
                        if js('Boolean(location.hash&&document.getElementById(location.hash.slice(1)).open)'):
                            break
                        time.sleep(0.05)
                    checks['lineage_link_opens_entry'] = js('document.getElementById(location.hash.slice(1)).open')
                    assert checks['lineage_link_opens_entry']
            elif record['kind'] == 'size_momentum_study':
                for _ in range(50):
                    if js('document.readyState==="complete"&&document.querySelectorAll("main table").length>=2'):
                        break
                    time.sleep(0.1)
                checks = {'render_mode':render_mode,
                          'book_rows':js('document.querySelectorAll("main table")[0].rows.length-1'),
                          'comparison_rows':js('document.querySelectorAll("main table")[1].rows.length-1'),
                          'cost_assumption_visible':js('document.body.innerText.includes("年化 100 bps")'),
                          'size_limit_visible':js('document.body.innerText.includes("不等于微盘排除")'),
                          'no_horizontal_overflow':js('document.documentElement.scrollWidth<=window.innerWidth')}
                assert checks['book_rows'] == len(record['books'])
                assert checks['comparison_rows'] == len(record['comparisons'])
                assert checks['cost_assumption_visible'] and checks['size_limit_visible'] and checks['no_horizontal_overflow']
                checks['visible_books'] = js('Array.from(document.querySelectorAll("main table")[0].rows).slice(1).map(r=>r.cells[0].innerText)')
                assert checks['visible_books'] == list(record['books'])
            else:
                for _ in range(50):
                    if js('document.readyState==="complete"&&Boolean(document.querySelector("main table"))'):
                        break
                    time.sleep(0.1)
                checks = {'render_mode':render_mode,
                          'sensitivity_rows':js('document.querySelector("main table").rows.length-1'),
                          'source_run_visible':js('document.body.innerText.includes('+json.dumps(record['source_run_id'])+')'),
                          'unreconstructed_section_visible':js('document.body.innerText.includes("没有重建的内容")'),
                          'no_horizontal_overflow':js('document.documentElement.scrollWidth<=window.innerWidth')}
                assert checks['sensitivity_rows'] == len(record['block_sensitivity'])
                assert checks['source_run_visible'] and checks['unreconstructed_section_visible'] and checks['no_horizontal_overflow']
            if screenshot:
                js('document.querySelectorAll(".library-entry").forEach(x=>x.open=false);window.scrollTo(0,0)')
                try:
                    image = call('Page.captureScreenshot', {'format':'png','captureBeyondViewport':False}, session)
                    screenshot.write_bytes(base64.b64decode(image['data']))
                    checks['screenshot'] = {'status':'saved', 'path':str(screenshot.resolve())}
                except websocket.WebSocketTimeoutException:
                    # A failed optional image must not discard completed DOM checks.
                    checks['screenshot'] = {'status':'timeout', 'path_written_this_run':False}
        finally:
            if ws:
                try:
                    ws.send(json.dumps({'id':9999,'method':'Browser.close'}))
                except Exception:
                    pass
                ws.close()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=5)
    checks['temporary_profile_removed'] = not profile.exists()
    if not checks['temporary_profile_removed']:
        raise RuntimeError('Browser profile cleanup did not complete: '+str(profile))
    return checks


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('html', type=Path)
    parser.add_argument('--screenshot', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.html, args.screenshot), indent=2))
