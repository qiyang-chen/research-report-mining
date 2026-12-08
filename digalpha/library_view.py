"""Small local HTML views for research leads and the evidence index."""

import html
import hashlib
import json
from urllib.parse import quote


def _local(name, label):
    return '<a href="./' + quote(name, safe='') + '">' + html.escape(label) + '</a>'


def _external(url, label):
    if not isinstance(url, str) or not url.startswith('https://'):
        return html.escape(label)
    return '<a href="' + html.escape(url, quote=True) + '">' + html.escape(label) + '</a>'


def _anchor(key):
    return 'entry-' + hashlib.sha256(key.encode()).hexdigest()[:16]


def _entry_link(key):
    return '<a href="#' + _anchor(key) + '">' + html.escape(key) + '</a>'


def render_source_scan(record):
    esc = html.escape
    parts = ['<p>只读取小型文献元数据；不下载个股信号或行情，不执行外部代码，不调用模型。</p>',
             '<p>来源：' + _external(record['source']['url'], record['source']['title']) + '</p>',
             f'<p>目录共 {record["registry_rows"]} 条，本次保留 {len(record["selected_entries"])} 条，按标识符排列。条目均待核对，不代表本项目已经实现。</p>',
             '<table><tr><th>标识</th><th>名称</th><th>原文作者 / 年份</th><th>数据类别</th><th>上游分类</th><th>代码定义入口</th></tr>']
    for lead in record['selected_entries']:
        parts.append('<tr>' + ''.join('<td>' + cell + '</td>' for cell in (
            esc(lead['registry_id']), esc(lead['name']), esc(lead['authors'] + ' / ' + lead['year']),
            esc(lead['data_category']), esc(lead['registry_category']), _external(lead['code_url'], '查看上游定义'))) + '</tr>')
    parts.append('</table><details><summary>元数据版本</summary><pre>' + esc(json.dumps({key: record.get(key) for key in ('retrieved_utc','metadata_bytes','registry_sha256','category_counts')}, ensure_ascii=False, indent=2)) + '</pre></details>')
    return ''.join(parts)


def render_library(record):
    esc = html.escape
    scopes = sorted(record['namespace_counts'])
    keys = {item['key'] for item in record['entries']}
    parts = [f'<p>共 {record["entry_count"]} 个按用途区分的条目、{record["evidence_count"]} 条实验记录。保留负面结果，不按留出收益排名，不自动批准使用。</p>',
             '<p>合成检查、行业组合、已发表因子和待核对文献分别显示。同名信号在不同数据域中不合并。</p>',
             '<div class="library-controls"><label>搜索名称、公式、来源或结论 <input id="library-query" type="search" placeholder="例如 momentum、bankruptcy、MaxRet"></label> ',
             '<label>范围 <select id="library-scope"><option value="">全部</option>',
             ''.join('<option value="' + esc(scope, quote=True) + '">' + esc(scope) + '</option>' for scope in scopes),
             '</select></label> <label><input type="checkbox" id="library-failures"> 仅显示终止失败</label><p id="library-count" aria-live="polite"></p></div>',
             '<div id="library-entries">']
    quarantined = record.get('quarantined_reports', [])
    blocked_inputs=[(identifier,run) for identifier,run in record['runs'].items()
                    if run.get('input_integrity',{}).get('status') in {'blocked','unverified'}]
    if blocked_inputs:
        panel=['<section id="input-integrity"><h2>输入价格口径待核实</h2><p class="banner">以下实验缺少有效价格口径检查，或同源检查已发现冲突。原文件保留；收益和 IC 暂停用于比较。历史报告页是原始档案，未被改写。</p><ul>']
        for identifier,run in blocked_inputs:
            check=run['input_integrity']
            links='；'.join(_local(record['runs'][i]['html_file'] or record['runs'][i]['file'],'价格检查') for i in check['audit_run_ids'])
            for identifier_basis in check.get('basis_audit_run_ids',[]):
                basis_run=record['runs'][identifier_basis]
                links+='；'+_local(basis_run['html_file'] or basis_run['file'],'收益口径与衔接诊断')
            for identifier_quote in check.get('related_quote_audit_run_ids',[]):
                quote_run=record['runs'][identifier_quote]
                links+='；'+_local(quote_run['html_file'] or quote_run['file'],'备选 VWAP 数据诊断（未用于原实验）')
            panel.append('<li>'+_local(run['html_file'] or run['file'],identifier)+'：'+esc(check['status'])+' '+links+'</li>')
        panel.append('</ul></section>')
        parts.insert(2,''.join(panel))
    if record.get('return_basis_audits'):
        panel=['<section id="return-basis"><h2>收益口径与衔接诊断</h2><p>区分原始收益、复权收益和无法判断的情况；诊断不解除回测阻塞，也不修改价格。</p><ul>']
        for audit in record['return_basis_audits']:
            run=record['runs'][audit['run_id']]
            panel.append('<li>'+_local(run['html_file'] or run['file'],audit['run_id'])+'<pre>'+
                         esc(json.dumps({'口径分类':audit['convention_counts'],'衔接证据':audit['bridge_counts']},ensure_ascii=False,indent=2))+'</pre></li>')
        panel.append('</ul></section>')
        parts.insert(2,''.join(panel))
    if record.get('quote_contract_audits'):
        panel=['<section id="quote-contract"><h2>备选 VWAP 数据契约</h2><p>时间方向、复权变化与计价单位分别检查；结果不改变旧实验或批准回测。</p><ul>']
        for audit in record['quote_contract_audits']:
            run=record['runs'][audit['run_id']]
            panel.append('<li>'+_local(run['html_file'] or run['file'],'完整报价与收益契约报告')+
                         '；向前方向独占匹配 '+str(audit['direction_evidence']['forward_only'])+
                         '，向后方向独占匹配 '+str(audit['direction_evidence']['backward_only'])+
                         '，非断点复权变化差异 '+str(audit['adjustment_evidence']['ordinary_disagreements'])+'。</li>')
        panel.append('</ul></section>')
        parts.insert(2,''.join(panel))
    if quarantined:
        reasons = {'missing_or_invalid_report_pair': '报告配对缺失或无效',
                   'invalid_publication_metadata': '发布信息无效',
                   'workflow_output_not_committed': '工作流尚未提交此结果'}
        panel = ['<section id="quarantined-reports"><h2>暂未纳入证据的报告</h2>',
                 '<p>文件仍保留，以下结果不计入因子证据。需要核查执行记录后处理，系统不会自动删除。</p><ul>']
        for row in quarantined:
            panel.append('<li>'+_local(row['file'], row['run_id'])+'：'+esc(reasons[row['reason']])+'</li>')
        panel.append('</ul></section>')
        parts.insert(2, ''.join(panel))
    if record.get('inference_checks'):
        diagnostics = ['<section id="inference-checks"><p class="banner">统计校准已加入：联合区间的实际覆盖率取决于收益过程和区块长度。请结合下方已知真值模拟判断正结果；历史正区间仍是探索性记录。</p>']
        for check in record['inference_checks']:
            run = record['runs'][check['run_id']]
            diagnostics.append('<details><summary>已知真值模拟：'+esc(check['run_id'])+'</summary><p>'+_local(run['html_file'] or run['file'], '完整校准报告')+'；每种过程 '+str(check['design']['trials'])+' 次模拟，'+str(check['design']['months'])+' 月、'+str(check['design']['contrasts'])+' 项对照。仅校准统计方法，不新增市场因子证据。括号为单元格 Wilson 95% 区间。</p>')
            diagnostics.append('<div class="scroll"><table><tr><th>过程</th><th>方法／区块（月）</th><th>无效组联合覆盖率（目标 95%）</th><th>无效组任一正误报</th><th>注入首项检出率</th></tr>')
            for cell in check['coverage_grid']:
                columns = []
                for key in ('null_joint_coverage', 'null_any_joint_positive', 'alternative_first_joint_positive'):
                    r = cell['rates'][key]
                    columns.append(f'{r["rate"]:.1%} [{r["wilson_95"][0]:.1%}, {r["wilson_95"][1]:.1%}]')
                diagnostics.append('<tr class="inference-cell"><td>'+esc(cell['scenario'])+'</td><td>'+esc(cell.get('method', str(cell['block_months'])))+'</td>'+''.join('<td>'+v+'</td>' for v in columns)+'</tr>')
            diagnostics.append('</table></div></details>')
        diagnostics.append('</section>')
        parts.insert(2, ''.join(diagnostics))
    if record.get('inference_applications'):
        audits = ['<section id="inference-applications"><h2>已有实验的推断敏感性</h2><p>同一收益路径的事后核对，保留原实验结论，不新增因子证据或选择最佳检验。</p><ul>']
        for audit in record['inference_applications']:
            run = record['runs'][audit['run_id']]
            audits.append('<li>'+_local(run['html_file'] or run['file'], audit['run_id'])+'；原实验 '+esc(audit['source_run_id'])+'；主要对照 '+esc(' vs '.join(audit['primary_comparison']))+'</li>')
        audits.append('</ul></section>')
        parts.insert(2, ''.join(audits))
    for row in record['entries']:
        title = row.get('name', row['id'])
        latest = row['evidence'][-1]['outcome'] if row['evidence'] else (f'研究定义；关联 {len(row["related_entry_keys"])} 个分类实验条目' if row.get('related_entry_keys') else '研究定义；尚无关联实验')
        failure = any(e['outcome'].startswith('failed_') for e in row['evidence'])
        parts.append('<details id="' + _anchor(row['key']) + '" class="library-entry" data-scope="' + esc(row['namespace'], quote=True) + '" data-failed="' + str(int(failure)) + '"><summary>' + esc(title) + ' · ' + esc(row['namespace']) + ' · ' + esc(latest) + '</summary>')
        parts.append('<p>标识：' + esc(row['key']) + '；实验数：' + str(row['run_count']) + '；保存的定义版本：' + str(len(row['definitions'])) + '</p>')
        if row['catalog_card_id']:
            parts.append('<p>对应当前研究卡：' + esc(row['catalog_card_id']) + '</p>')
        if row['parent_keys']:
            parts.append('<p>声明的父项 / 组合输入：' + '，'.join(_entry_link(key) if key in keys else esc(key) for key in row['parent_keys']) + '</p>')
        if row.get('related_cards'):
            parts.append('<p>相关定义模板（不合并实验结果）：' + '，'.join(_entry_link('catalog:' + link['card_id']) for link in row['related_cards']) + '</p>')
        if row.get('related_entry_keys'):
            parts.append('<p>相关实验条目；数据域、参数和组合可能不同：</p><ul>' + ''.join('<li>' + _entry_link(key) + '</li>' for key in row['related_entry_keys']) + '</ul>')
        if row['source_ids']:
            parts.append('<p>研究来源：' + esc(', '.join(row['source_ids'])) + '</p>')
        parts.append('<table><tr><th>实验 / 数据</th><th>阶段</th><th>结论</th><th>指标与限制</th></tr>')
        for evidence in row['evidence']:
            run = record['runs'][evidence['run_id']]
            target = run['html_file'] or run['file']
            label = _local(target, evidence['run_id'])
            for audit_id in run.get('inference_audit_run_ids', []):
                audit_run = record['runs'][audit_id]
                label += '<br>'+_local(audit_run['html_file'] or audit_run['file'], '推断敏感性核对')
            reuse = ('；同源留出复用' if run['holdout_reused_locally'] else '') + ('；相关市场时段已观察' if run['related_market_history_seen'] else '')
            reuse += '；' + {'workflow_commit_verified': '工作流提交已核验',
                            'standalone_pair_without_workflow_receipt': '独立命令报告，无工作流提交记录'}.get(run.get('admission'), '历史报告，未追认工作流提交')
            return_basis = run.get('daily_return_basis', 'not_recorded')
            if return_basis != 'not_recorded':
                reuse += '；日收益：' + {'parsed_source_daily_returns': '源文件数值', 'price_pct_change': '价格反推'}.get(return_basis, return_basis)
            brief = {key: value for key, value in evidence.items() if key not in {'run_id','phase','outcome','definition_sha256','archived_metrics'}}
            if 'archived_metrics' in evidence: brief['输入状态']='指标仅保存在原始档案和索引的 archived_metrics 中；暂停比较。'
            parts.append('<tr><td>' + label + '<br>' + esc(run['data_kind'] + reuse) + '</td><td>' + esc(evidence['phase']) + '</td><td>' + esc(evidence['outcome']) + '</td><td><pre>' + esc(json.dumps(brief, ensure_ascii=False, indent=2)) + '</pre></td></tr>')
        parts.append('</table><details><summary>定义与来源快照</summary><pre>' + esc(json.dumps(row['definitions'], ensure_ascii=False, indent=2)) + '</pre></details></details>')
    parts.append('</div><h2>没有关联结果的计划</h2><p>不能仅凭缺少结果判断计划已失败、完成或仍在运行。</p><ul>')
    for plan in record['unresolved_plans']:
        parts.append('<li>' + _local(plan['file'], plan['plan_id']) + '：' + str(plan['candidate_count']) + ' 个预设候选</li>')
    if not record['unresolved_plans']:
        parts.append('<li>本地已登记计划都有结果或终止记录。</li>')
    parts.append('</ul><h2>登记的执行失败</h2><ul>')
    for failure in record.get('failed_attempts', []):
        parts.append('<li>' + _local(failure['file'], failure['run_id']) + '：' + esc(failure['error_summary']) + '</li>')
    parts.append('</ul><h2>研究来源</h2><ul>')
    for source in record['source_catalog']:
        parts.append('<li>' + _external(source['url'], source['title']) + '</li>')
    parts.append('</ul><style>.library-controls{position:sticky;top:0;background:#edf3f8;padding:12px;z-index:1}.library-controls input,.library-controls select{font:inherit;max-width:100%}.library-entry{scroll-margin-top:180px}.library-entry[hidden]{display:none}.library-entry td{vertical-align:top}.library-entry pre{margin:0;font-size:12px;text-align:left}</style>')
    parts.append('''<script>
(()=>{const query=document.getElementById('library-query'),scope=document.getElementById('library-scope'),fail=document.getElementById('library-failures'),count=document.getElementById('library-count');
const rows=Array.from(document.querySelectorAll('.library-entry')).map(node=>({node,text:node.textContent.toLowerCase()}));
function filter(){let visible=0;const terms=query.value.toLowerCase().trim().split(/\\s+/).filter(Boolean);for(const row of rows){const ok=(!scope.value||row.node.dataset.scope===scope.value)&&(!fail.checked||row.node.dataset.failed==='1')&&terms.every(term=>row.text.includes(term));row.node.hidden=!ok;visible+=Number(ok);}count.textContent='显示 '+visible+' / '+rows.length+' 个条目';}
function focusHash(){const target=document.getElementById(location.hash.slice(1));if(target&&target.classList.contains('library-entry')){query.value='';scope.value='';fail.checked=false;filter();target.open=true;target.scrollIntoView({block:'start'});}}
query.addEventListener('input',filter);scope.addEventListener('change',filter);fail.addEventListener('change',filter);window.addEventListener('hashchange',focusHash);filter();focusHash();})();
</script>''')
    return ''.join(parts)
