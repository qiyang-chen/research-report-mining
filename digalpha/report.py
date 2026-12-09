"""Small, self-contained reports: summaries and period-level diagnostics only."""

import html
import json
import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from uuid import uuid4

from .storage import BoundedStore
from .library_view import render_library, render_source_scan

_PUBLICATION = ContextVar('digalpha_publication_context', default=None)


@contextmanager
def workflow_publication(context):
    """Bind every report from an operation, even if it forgets provenance fields."""
    if _PUBLICATION.get() is not None:
        raise ValueError('Nested workflow publication is not supported.')
    token = _PUBLICATION.set(dict(context))
    try:
        yield
    finally:
        _PUBLICATION.reset(token)


def _number(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.2%}" if percent else f"{value:.3f}"


def _curve(periods):
    if not periods:
        return ""
    values = [1.0]
    for item in periods:
        values.append(values[-1] * (1 + item["net_return"]))
    low, high = min(values), max(values)
    span = max(high - low, 0.001)
    points = " ".join(f"{10 + i * 280 / (len(values)-1):.1f},{70 - (v-low) / span * 60:.1f}" for i, v in enumerate(values))
    return f'<svg viewBox="0 0 300 80" width="300" height="80" role="img" aria-label="Holdout net NAV curve"><polyline points="{points}" fill="none" stroke="#2864b4" stroke-width="2"/></svg>'


def _audit_section(audit):
    esc = html.escape
    parts = [f'<h2>数据质量审计：{esc(audit["start"])} — {esc(audit["end"])}</h2>',
             '<p>仅报告可观察的问题，不自动修复，不认证历史时点信息，也不用事后缺失值掩码筛选交易。</p>',
             '<table><tr><th>字段</th><th>可投资记录中的缺失数</th><th>缺失比例</th><th>本模式需要</th></tr>']
    for name, value in audit["field_quality"].items():
        parts.append(f'<tr><td>{esc(name)}</td><td>{value["missing_while_eligible"]}</td><td>{_number(value["missing_fraction_while_eligible"], True)}</td><td>{"是" if value["required_for_this_mode"] else "不适用"}</td></tr>')
    parts.append('</table><ul>')
    for issue in audit["issues"]:
        parts.append('<li>' + esc(json.dumps(issue, ensure_ascii=False)) + '</li>')
    parts.append('</ul>')
    if audit["symbol_details"]:
        parts.append('<details><summary>定位异常证券</summary><pre>' + esc(json.dumps(audit["symbol_details"], ensure_ascii=False, indent=2)) + '</pre></details>')
    return "".join(parts)


def render_report(record: dict, catalog: dict | None = None) -> str:
    esc = html.escape
    kind = record["kind"]
    sections = [f"<h1>digAlpha 因子研究记录</h1><p>{esc(kind)}</p>"]
    if kind == "synthetic_engineering_check" or record.get("data_kind") == "synthetic":
        sections.append('<p class="banner">合成数据工程验证：这些数字不代表真实市场收益，也不证明发现了有效因子。</p>')
    if kind == "factor_evidence_library":
        sections.append(render_library(record))
    elif kind == "research_registry_scan":
        sections.append(render_source_scan(record))
    elif kind in {'research_feed_delta','research_inbox'}:
        from .research_feed_view import render_feed_view
        sections.append(render_feed_view(record))
    elif kind == 'china_price_integrity_audit':
        from .china_price_integrity import render_price_audit
        sections.append(render_price_audit(record))
    elif kind == 'china_return_basis_audit':
        from .china_basis import render_basis_audit
        sections.append(render_basis_audit(record))
    elif kind == 'china_quote_contract_audit':
        from .china_quote_contract import render_quote_contract
        sections.append(render_quote_contract(record))
    elif kind == 'china_amplitude_study':
        from .china_amplitude import render_china
        sections.append(render_china(record))
    elif kind == 'china_vwap_study':
        from .china_vwap import render_native
        sections.append(render_native(record))
    elif kind == 'china_complete_case_study':
        from .china_complete_case import render_complete
        sections.append(render_complete(record))
    elif kind == 'china_complete_case_attribution':
        from .china_attribution import render_attribution
        sections.append(render_attribution(record))
    elif kind == 'china_factor_stability_audit':
        from .china_stability import render_stability
        sections.append(render_stability(record))
    elif kind == 'china_execution_study':
        from .china_execution import render_execution
        sections.append(render_execution(record))
    elif kind == "data_quality_audit":
        sections.append(_audit_section(record))
    elif kind == 'industry_seasonality_study':
        sections.append('<h2>美国行业收益季节性：固定对照实验</h2><p class="banner">49 个已发表行业研究组合的代理实验。历史已被多轮观察，不是个股复现或新留出验证。</p>')
        sections.append('<p>评价 '+esc(record['evaluation_months'][0])+' — '+esc(record['evaluation_months'][-1])+'，主要比较为动量与季节性固定融合对普通动量。全部八种方案保留；发展期不选模型。</p>')
        sections.append('<div class="scroll"><table><tr><th>组合</th><th>发展期净 Sharpe</th><th>无摩擦</th><th>基础成本</th><th>压力成本</th><th>基础最大回撤</th><th>月均实际交易额／净值</th><th>描述性 Rank IC</th></tr>')
        for name,b in record['books'].items():
            costs=b['cost_scenarios']; m=b['metrics']
            cells=[_number(record['development'][name]['excess_sharpe'])]+[_number(costs[c]['metrics']['excess_sharpe']) for c in ('frictionless','base','stress')]
            cells += [_number(m['max_drawdown'],True),_number(m['mean_monthly_traded_notional']),_number(b['rank_ic']['mean'])]
            sections.append('<tr><td>'+esc(name)+'</td>'+''.join('<td>'+v+'</td>' for v in cells)+'</tr>')
        sections.append('</table></div><h2>全部十项对照与四种检验</h2><p>主要方法为预先固定的 studentized_b12_l6；其他方法仅作敏感性检查。额外的 24 月区块／HAC12 考虑年度依赖，但尚未针对这种过程校准，短样本下区块数量有限。指标为月度 Sharpe × √12，联合区间不校正本项目跨轮搜索。</p><div class="scroll"><table><tr><th>比较</th>'+''.join('<th>'+esc(k)+'</th>' for k in record['inference'])+'</tr>')
        for i,pair in enumerate(record['protocol']['contrasts']):
            cells=[]
            for detail in record['inference'].values():
                b=detail['bands'][i]; cells.append('<td>['+_number(b['simultaneous_low_95'])+', '+_number(b['simultaneous_high_95'])+']</td>')
            sections.append('<tr><td>'+esc(' vs '.join(pair))+'</td>'+''.join(cells)+'</tr>')
        sections.append('</table></div>')
        diagnostics={name:{k:b[k] for k in ('target_diagnostics','risk_regression')} for name,b in record['books'].items()}
        for title,value in [('固定公式',record['candidate_definitions']),('固定协议',record['protocol']),('风险暴露与持仓诊断',diagnostics),('解释范围',record['limitations'])]:
            sections.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(value,ensure_ascii=False,indent=2))+'</pre></details>')
        sections.append('<p>精简月度输入及完整资金路径仅保存在对应 JSON 中，页面不重复嵌入输入矩阵。原始下载内容未保存。</p>')
    elif kind == 'study_inference_sensitivity_audit':
        p = record['protocol']
        sections.append('<p class="banner">同一已观察收益路径的推断敏感性核对。原组合、成本和历史结果保持不变；不挑选最佳检验，不新增市场证据。</p>')
        sections.append('<p>原实验 '+esc(record['source_run_id'])+'；评价 '+esc(record['evaluation_first'])+' — '+esc(record['evaluation_last'])+'，'+str(record['evaluation_months'])+' 个月。主要对照：'+esc(' vs '.join(p['primary_comparison']))+'。</p>')
        sections.append('<p>每种方法 '+str(p['bootstrap_repeats'])+' 次同步重采样，所有十五项对照保留。模拟校准仅作为方法背景，未在此命令中重新模拟，也不保证这些市场收益上的覆盖率。</p>')
        sections.append('<div class="scroll"><table><tr><th>方法</th><th>主要 Sharpe 差</th><th>主要联合区间</th><th>主要区间全宽</th><th>全组平均宽度</th><th>正／负区间数</th></tr>')
        for name, detail in record['method_summary'].items():
            band = detail['primary_interval']
            sections.append('<tr><td>'+esc(name)+'</td><td>'+_number(band['difference'])+'</td><td>['+_number(band['simultaneous_low_95'])+', '+_number(band['simultaneous_high_95'])+']</td><td>'+_number(detail['primary_joint_width'])+'</td><td>'+_number(detail['mean_joint_width'])+'</td><td>'+str(len(detail['positive_joint_indices']))+' / '+str(len(detail['negative_joint_indices']))+'</td></tr>')
        sections.append('</table></div><h2>全部对照的逐项联合区间</h2><div class="scroll"><table><tr><th>配对</th>'+''.join('<th>'+esc(name)+'</th>' for name in p['methods'])+'</tr>')
        for j, pair in enumerate(p['contrasts']):
            cells = []
            for name in p['methods']:
                b = record['inference'][name]['bands'][j]
                cells.append('<td>['+_number(b['simultaneous_low_95'])+', '+_number(b['simultaneous_high_95'])+']</td>')
            sections.append('<tr><td>'+esc(' vs '.join(pair))+'</td>'+''.join(cells)+'</tr>')
        sections.append('</table></div><h2>时间相关与年度算术合计诊断</h2><p>12 月合计诊断使用估计的自协方差，表示算术收益之和；它不是复利净值 Sharpe，也不替换原月度缩放指标。短样本估计可能不稳定。</p><div class="scroll"><table><tr><th>组合</th><th>月度 Sharpe × √12</th><th>12 月算术合计 Sharpe</th><th>合计方差／独立假设方差</th><th>1 月相关</th></tr>')
        for name, d in record['book_diagnostics'].items():
            sections.append('<tr><td>'+esc(name)+'</td><td>'+_number(d['scaled_monthly_sharpe_ddof1'])+'</td><td>'+_number(d['arithmetic_12month_sum_sharpe'])+'</td><td>'+_number(d['aggregate_variance_to_iid_ratio'])+'</td><td>'+_number(d['pearson_acf']['1'])+'</td></tr>')
        sections.append('</table></div>')
        for title, value in [('配对影响分数与标准误', record['contrast_diagnostics']), ('全部方法结果', record['inference']), ('固定核对协议', p), ('原文件引用', {k: record[k] for k in ('source_reference', 'calibration_reference', 'protocol_reference')}), ('解释范围', record['limitations'])]:
            sections.append('<details><summary>'+title+'</summary><pre>'+esc(json.dumps(value, ensure_ascii=False, indent=2))+'</pre></details>')
    elif kind in {'sharpe_interval_calibration', 'sharpe_inference_comparison'}:
        p = record['protocol']
        sections.append('<h2>Sharpe 区间已知真值校准</h2><p>每个过程 '+str(p['trials'])+' 次独立模拟，每次 '+str(p['months'])+' 个月、'+str(p['contrasts'])+' 项对照，重采样 '+str(p['bootstrap_repeats'])+' 次。完整网格保留，不依据结果选择区块。</p>')
        sections.append('<p>指标为月度均值／标准差 × √12；存在序列相关时不等于年度收益 Sharpe。无效方案真值全部为零；注入实验仅首项真值为 +0.5。括号为各单元格模拟频率的 Wilson 95% 区间，不是整张表的联合区间。</p>')
        if kind == 'sharpe_inference_comparison':
            sections.append('<p>方法对照：保留旧检验，新增逐次重估 HAC 标准误的 bootstrap-t。预设主要方法 '+esc(p['primary_method'])+'；各方法共享样本，区间宽度按对照及模拟平均，不表示各对照有相同半宽。</p>')
        sections.append('<div class="scroll"><table><tr><th>过程</th><th>方法／区块（月）</th><th>无效组联合覆盖率（目标 95%）</th><th>无效组任一正误报</th><th>注入首项检出率</th><th>平均联合区间宽度</th></tr>')
        for scenario, grid in record['results'].items():
            for block, value in grid.items():
                cells = []
                for field in ('null_joint_coverage', 'null_any_joint_positive', 'alternative_first_joint_positive'):
                    rate = value['rates'][field]
                    cells.append(_number(rate['rate'], True)+' ['+', '.join(_number(x, True) for x in rate['wilson_95'])+']')
                sections.append('<tr><td>'+esc(scenario)+'</td><td>'+esc(block)+'</td>'+''.join('<td>'+c+'</td>' for c in cells)+'<td>'+_number(value['mean_joint_width'])+'</td></tr>')
        sections.append('</table></div><details><summary>预先保存的协议、完整率与边界</summary><pre>'+esc(json.dumps({'protocol_reference': record['protocol_reference'], 'protocol': p, 'results': record['results'], 'limitations': record['limitations']}, ensure_ascii=False, indent=2))+'</pre></details>')
        if kind == 'sharpe_inference_comparison':
            sections.append('<details><summary>主要方法与旧方法的逐次配对覆盖变化</summary><p>只报告同一模拟上的覆盖交叉计数，不用它挑选获胜方法，也不是全网格校正后的显著性检验。</p><pre>'+esc(json.dumps(record['paired_primary_vs_legacy'], ensure_ascii=False, indent=2))+'</pre></details>')
    elif kind == 'offline_book_replay':
        sections.append('<p class="banner">离线复核保存的月度派生账本，不下载行情；这是内部一致性检查，不是新增市场验证。</p>')
        sections.append('<p>原记录：' + esc(record['source_run_id'] or '未编号') + '；类型：' + esc(record['source_kind']) + '</p>')
        sections.append(f'<p>检查 {record["monthly_period_rows_checked"]} 条月度账本、{record["summary_metric_fields_verified"]} 个汇总字段、{record["paired_comparisons_verified"]} 个原始配对区间。原始区间重采样 {record["original_inference_repeats"]} 次；敏感性分析每种区块 {record["sensitivity_repeats"]} 次。</p>')
        sections.append('<h2>固定区块敏感性</h2><p>主要对照：' + esc(record['primary_comparison']) + '；基线：' + esc(record['reference']) + '</p><table><tr><th>区块（月）</th><th>主要 Sharpe 差</th><th>联合 95% 区间</th><th>全组正下界数量</th></tr>')
        for length, detail in record['block_sensitivity'].items():
            band = detail['primary_sharpe_difference']
            interval = f'[{_number(band["simultaneous_low_95"])}, {_number(band["simultaneous_high_95"])}]' if band else '主要对照未覆盖'
            sections.append('<tr><td>' + esc(length) + '</td><td>' + _number(band['difference'] if band else None) + '</td><td>' + interval + '</td><td>' + str(len(detail['positive_joint_comparisons'])) + '</td></tr>')
        sections.append('</table><h2>没有重建的内容</h2><ul>' + ''.join('<li>' + esc(value) + '</li>' for value in record['not_reconstructed']) + '</ul>')
        sections.append('<details><summary>失败记录、IC 及全组区间</summary><pre>' + esc(json.dumps({'failed_books_checked': record['failed_books_checked'], 'ic_replay': record['ic_replay'], 'block_sensitivity': record['block_sensitivity']}, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == 'hedge_static_control_study':
        sections.append('<p class="banner">观察前轮结果后增加的静态配置对照。冻结参数只用评价前数据，但研究设计仍受此前结果启发；这不是新的独立留出。</p>')
        sections.append('<p>评价：' + esc(record['evaluation_first']) + ' — ' + esc(record['evaluation_last']) + '。主要对照：' + esc(' vs '.join(record['primary_comparison'])) + '。启动冻结使用 2011-12 至 2016-11 的 beta；开发期冻结使用 1990—2016 年因果仓位均值，再统一权益总敞口为 2。</p>')
        sections.append('<p>保留十二组方案、十五项比较、五种区块长度和两个随机种子。所有成本仍为代理，长区块在短评价期内有效块数有限；没有挑选结果最好的一组设置。</p><div class="scroll"><table><tr><th>方案</th><th>成本情景 Sharpe</th><th>平均动量系数</th><th>平均市场系数</th><th>解释对应的对照</th></tr>')
        for name, b in record['books'].items():
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(b['cost_proxy_adjusted']['excess_sharpe']) + '</td><td>' + _number(b['mean_momentum_multiplier']) + '</td><td>' + _number(b['mean_market_multiplier']) + '</td><td>' + esc(b['comparison_reference'] or '原始参照') + '</td></tr>')
        sections.append('</table></div><h2>主要增量对照的全部敏感性</h2><div class="scroll"><table><tr><th>区块／种子</th><th>Sharpe 差</th><th>联合 95% 区间</th><th>全组正区间数</th></tr>')
        for name, setting in record['block_seed_sensitivity'].items():
            band = next(c['paired_sharpe_difference'] for c in setting['comparisons'] if [c['left'], c['right']] == record['primary_comparison'])
            count = sum(c['paired_sharpe_difference']['simultaneous_low_95'] > 0 for c in setting['comparisons'])
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(band['difference']) + '</td><td>[' + _number(band['simultaneous_low_95']) + ', ' + _number(band['simultaneous_high_95']) + ']</td><td>' + str(count) + '</td></tr>')
        sections.append('</table></div>')
        diagnostics = {name: {key: book[key] for key in ('cost_scenarios', 'market_size_regression_gross', 'annualized_momentum_contribution', 'annualized_market_contribution', 'annualized_trade_proxy', 'annualized_short_borrow_proxy', 'annualized_market_financing_proxy')} for name, book in record['books'].items()}
        for title, value in [('全部十五项主要对照', record['comparisons']), ('成本和风险归因', diagnostics), ('启动与开发期冻结参数', record['frozen_parameters']), ('全部区块／种子结果', record['block_seed_sensitivity']), ('固定协议', record['study_protocol']), ('输入引用', record.get('input_reference', {})), ('研究限制', record['limitations'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == 'hedge_exposure_attribution_audit':
        sections.append('<p class="banner">观察结果后做的归因核对。全评价期平均仓位含有未来信息，只用于解释已有收益，不能当作可交易对照或新因子。</p>')
        sections.append('<p>原实验：' + esc(record['source_run_id']) + '。分解年化算术收益为平均敞口贡献与仓位／收益协方差贡献；不修改原实验规则或联合区间。</p>')
        sections.append('<div class="scroll"><table><tr><th>方案</th><th>动态成本 Sharpe</th><th>事后均值仓位成本 Sharpe</th><th>固定市场敞口年贡献</th><th>动量权重变化年贡献</th><th>市场权重变化年贡献</th></tr>')
        for name, b in record['books'].items():
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(b['observed_dynamic_metrics']['cost_proxy_adjusted']['excess_sharpe']) + '</td><td>' + _number(b['constant_mean_exposure_hindsight_metrics']['cost_proxy_adjusted']['excess_sharpe']) + '</td><td>' + _number(b['annualized_constant_exposure_components']['market'], True) + '</td><td>' + _number(b['annualized_weight_return_covariance_components']['momentum'], True) + '</td><td>' + _number(b['annualized_weight_return_covariance_components']['market'], True) + '</td></tr>')
        sections.append('</table></div><p>事后常量仓位只是代数归因工具，并非新的样本外竞争策略；若原仓位变号，常量对照的总敞口还可能更小。</p>')
        for title, value in [('归因恒等式', record['formula']), ('完整归因与费用', record['books']), ('解释范围', record['limitations'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == 'size_momentum_hedge_study':
        sections.append('<p class="banner">只用过去信息估计市场对冲，不使用未来实际 beta。输入复用已观察的大小盘动量报告；这是风险配置实验，不能当作新个股 alpha。</p>')
        source_file = record.get('input_reference', {}).get('source_report_file', '')
        if re.fullmatch(r'run-[A-Za-z0-9-]+\.json', source_file):
            sections.append('<p>复核依赖同目录的<a href="' + esc(source_file, quote=True) + '">原始输入报告 JSON</a>，内容指纹：<code>' + esc(record['input_reference']['source_report_sha256']) + '</code>。</p>')
        sections.append('<p>评价：' + esc(record['evaluation_first']) + ' — ' + esc(record['evaluation_last']) + '。主要对照：' + esc(' vs '.join(record['primary_comparison'])) + '。每个规模组比较不对冲、1964—1989 年冻结比例，以及截至前两个月的 60 月滚动比例。</p>')
        sections.append('<p>多空动量与市场腿的权益总敞口统一为 2，实际成分重叠、保证金和交易容量未知。成本是目标变化、空头借券与额外市场融资的固定代理情景；不代表真实净收益。市场收益已减 RF，不重复扣除。</p>')
        sections.append('<div class="scroll"><table><tr><th>方案</th><th>原始 Sharpe</th><th>成本情景 Sharpe</th><th>平均动量系数</th><th>平均市场系数</th><th>动量年贡献</th><th>市场年贡献</th></tr>')
        for name, book in record['books'].items():
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(book['gross']['excess_sharpe']) + '</td><td>' + _number(book['cost_proxy_adjusted']['excess_sharpe']) + '</td><td>' + _number(book['mean_momentum_multiplier']) + '</td><td>' + _number(book['mean_market_multiplier']) + '</td><td>' + _number(book['annualized_momentum_contribution'], True) + '</td><td>' + _number(book['annualized_market_contribution'], True) + '</td></tr>')
        sections.append('</table></div><h2>全组联合比较：3 月区块</h2><table><tr><th>对照</th><th>Sharpe 差</th><th>联合 95% 区间</th></tr>')
        for c in record['comparisons']:
            b = c['paired_sharpe_difference']
            sections.append('<tr><td>' + esc(c['left']+' vs '+c['right']) + '</td><td>' + _number(b['difference']) + '</td><td>[' + _number(b['simultaneous_low_95']) + ', ' + _number(b['simultaneous_high_95']) + ']</td></tr>')
        sections.append('</table>')
        diagnostics = {name: {key: book[key] for key in ('cost_scenarios', 'market_size_regression_gross', 'annualized_trade_proxy', 'annualized_short_borrow_proxy', 'annualized_market_financing_proxy')} for name, book in record['books'].items()}
        for title, value in [('成本与风险诊断', diagnostics), ('连接期结果', record['phases']['bridge']), ('赢家与输家 beta', record['leg_market_betas']), ('区块敏感性', record['block_sensitivity']), ('固定规则', record['study_protocol']), ('原输入报告引用', record.get('input_reference', {})), ('研究限制', record['limitations'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == 'size_momentum_study':
        sections.append('<p class="banner">美国公开的大小盘动量分组研究。六组方案和七项对照全部保留；评价历史已被观察，不能作为新发现个股 alpha 的证明。</p>')
        sections.append('<p>主要评价：' + esc(record['evaluation_first']) + ' — ' + esc(record['evaluation_last']) + '。主要对照：' + esc(' vs '.join(record['primary_comparison'])) + '。vw 为组内市值加权，ew 为组内等权；balanced 表示大小盘各半。</p>')
        sections.append('<p>大小盘按每月 NYSE 市值中位数划分，不等于微盘排除或流动性筛选。以下为多 1／空 1 的收益差，不给出资金净值。成本情景仅每月扣除年化 100 bps 的十二分之一；未知的真实换手和借券成本未被测量。</p>')
        sections.append('<div class="scroll"><table><tr><th>组合</th><th>原始 Sharpe</th><th>成本情景 Sharpe</th><th>原始年化均值</th><th>胜者超额贡献</th><th>负败者超额贡献</th><th>收支平衡年拖累 bps</th></tr>')
        for name, book in record['books'].items():
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(book['gross']['excess_sharpe']) + '</td><td>' + _number(book['cost_proxy_adjusted']['excess_sharpe']) + '</td><td>' + _number(book['gross']['annualized_mean_excess_return'], True) + '</td><td>' + _number(book['annualized_winner_excess_contribution'], True) + '</td><td>' + _number(book['annualized_negative_loser_excess_contribution'], True) + '</td><td>' + _number(book['break_even_annual_total_drag_bps']) + '</td></tr>')
        sections.append('</table></div><p>胜者与负败者的超额贡献相加等于原始收益差。收支平衡拖累只是样本算术均值，不是容量估计。</p><h2>全组联合对照：3 个月区块</h2><table><tr><th>对照</th><th>Sharpe 差</th><th>联合 95% 区间</th></tr>')
        for c in record['comparisons']:
            b = c['paired_sharpe_difference']
            sections.append('<tr><td>' + esc(c['left']+' vs '+c['right']) + '</td><td>' + _number(b['difference']) + '</td><td>[' + _number(b['simultaneous_low_95']) + ', ' + _number(b['simultaneous_high_95']) + ']</td></tr>')
        sections.append('</table>')
        diagnostics = {name: {key: book[key] for key in ('cost_scenarios', 'market_size_regression_gross')} for name, book in record['books'].items()}
        for title, value in [('成本情景与描述性风险回归', diagnostics), ('历史阶段与大小盘相关性', record['phases']), ('官方 Mom 重建核对', record['published_mom_audit']), ('1／3／6 月区块', record['block_sensitivity']), ('固定研究规则', record['study_protocol']), ('来源', record.get('data_identity', {})), ('研究限制', record['limitations'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == 'factor_mixture_study':
        sections.append('<p class="banner">美国已发表的动量、价值与经营盈利因子组合；这是因子配置与风险分散实验，不是新增的个股 alpha。成本仅是情景代理，不含未知的成分换手和实际借券成本。</p>')
        sections.append('<p>主要评价：' + esc(record['evaluation_first']) + ' — ' + esc(record['evaluation_last']) + '；风险校准为 1964—1989 年，1990—2016 年只作描述。固定 10 个组合、13 项联合对照。主要对照：' + esc(' vs '.join(record['primary_comparison'])) + '。</p>')
        sections.append('<p>权重非负且合计 1；滚动风险只用截至前两个月的 60 个月数据。各因子分别计算的双腿总敞口合计 2，成分重叠后的实际净额无法从公开序列恢复。下列收益为零投资收益差，不给出资金净值。</p><div class="scroll"><table><tr><th>组合</th><th>成本情景 Sharpe</th><th>年化算术均值</th><th>年化波动</th><th>Mom 平均权重</th><th>HML 平均权重</th><th>RMW 平均权重</th></tr>')
        for name, book in record['books'].items():
            m, w = book['cost_proxy_adjusted'], book['mean_factor_weights']
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(m['excess_sharpe']) + '</td><td>' + _number(m['annualized_mean_excess_return'], True) + '</td><td>' + _number(m['annualized_volatility'], True) + '</td>' + ''.join('<td>' + _number(w[f], True) + '</td>' for f in ('Mom', 'HML', 'RMW')) + '</tr>')
        sections.append('</table></div><h2>全组对照：固定 3 个月区块</h2><div class="scroll"><table><tr><th>对照</th><th>Sharpe 差</th><th>联合 95% 区间</th></tr>')
        for c in record['comparisons']:
            b = c['paired_sharpe_difference']
            sections.append('<tr><td>' + esc(c['left']+' vs '+c['right']) + '</td><td>' + _number(b['difference']) + '</td><td>[' + _number(b['simultaneous_low_95']) + ', ' + _number(b['simultaneous_high_95']) + ']</td></tr>')
        sections.append('</table></div><h2>成分贡献与暴露</h2><p>方差贡献可为负，反映分散作用。市场／SMB 回归仅描述共同变动，不认证个股市值中性；包含全部输入因子的回归也不能把固定混合解释为新 alpha。</p>')
        for name, b in record['books'].items():
            detail = {k: b[k] for k in ('annualized_mean_components', 'realized_variance_contribution', 'annualized_trade_proxy', 'annualized_borrow_proxy', 'market_size_regression_gross', 'ff5_momentum_spanning_gross', 'cost_scenarios')}
            sections.append('<details><summary>' + esc(name) + '：贡献、描述回归与成本</summary><pre>' + esc(json.dumps(detail, ensure_ascii=False, indent=2)) + '</pre></details>')
        for title, value in [('校准、连接、评价期成分相关性（Mom/HML/RMW）', record['phase_component_correlations']), ('历史连接段', record['historical_bridge']), ('1／3／6 月区块敏感性', record['block_sensitivity']), ('固定规则', record['study_protocol']), ('来源与版本', record.get('data_identity', {})), ('研究标记', record['flags'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind in {'momentum_crash_study', 'monthly_momentum_extension'}:
        monthly_extension = kind == 'monthly_momentum_extension'
        banner = 'French 美国月度动量十分组：使用同一月收益序列的 6／12 个月方差，在发表后日期上做历史评价。不是原论文日方差复现，也不是新收集的独立留出。' if monthly_extension else '美国原作者公布的个股动量十分组收益：历史复现，不能称为新留出验证。'
        sections.append('<p class="banner">' + banner + '以下是零投资收益差及成本情景，不是可交易净值。</p>')
        sections.append('<p>评价区间：' + esc(record['evaluation_first']) + ' — ' + esc(record['evaluation_last']) + '；固定 ' + str(record['candidate_count']) + ' 个组合。主要对照：' + esc(' vs '.join(record['primary_comparison'])) + '。</p>')
        sections.append('<p>主要方案的信息和回归标签均滞后两个月；lag1 仅作月末信息对照。乘数 1 对应多 1、空 1，总敞口 2；乘数上限 2 对应总敞口 4。</p>')
        sections.append('<div class="scroll"><table><tr><th>组合</th><th>原始 Sharpe</th><th>成本情景 Sharpe</th><th>年化算术均值</th><th>最差月收益差</th><th>反向比例</th><th>达到上限比例</th></tr>')
        for name, book in record['books'].items():
            m = book['cost_proxy_adjusted']
            sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(book['gross']['excess_sharpe']) + '</td><td>' + _number(m['excess_sharpe']) + '</td><td>' + _number(m['annualized_mean_excess_return'], True) + '</td><td>' + _number(m['worst_month'], True) + '</td><td>' + _number(book['fraction_reversed'], True) + '</td><td>' + _number(book['fraction_at_cap'], True) + '</td></tr>')
        sections.append('</table></div><h2>固定全组对照：3 个月区块</h2><div class="scroll"><table><tr><th>对照</th><th>Sharpe 差</th><th>联合 95% 区间</th></tr>')
        for c in record['comparisons']:
            b = c['paired_sharpe_difference']
            sections.append('<tr><td>' + esc(c['left'] + ' vs ' + c['right']) + '</td><td>' + _number(b['difference']) + '</td><td>[' + _number(b['simultaneous_low_95']) + ', ' + _number(b['simultaneous_high_95']) + ']</td></tr>')
        sections.append('</table></div>')
        if monthly_extension:
            sections.append('<p>风险尺度固定使用 1950—1989 年校准，未延长到 2016 年；1990—2016 年仅作描述，主要评价始于 2017 年。</p><details><summary>历史连接段：逐项描述，不用于挑选规则</summary><pre>' + esc(json.dumps(record['historical_bridge'], ensure_ascii=False, indent=2)) + '</pre></details>')
        for title, value in [('数据口径与日月收益差异', record.get('data_identity', {})), ('预设规则', record['study_protocol']), ('1、3、6 个月区块敏感性', record['block_sensitivity']), ('研究标记', record['flags'])]:
            sections.append('<details><summary>' + title + '</summary><pre>' + esc(json.dumps(value, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == "signal_diagnostics":
        sections.append(f'<p>来源：{esc(record["provenance"])}<br>仅开发期；留出边界：{record["holdout_start"]}；最后标签退出：{record["last_label_exit"]}</p>')
        joint = record.get("simultaneous_grid_inference", {})
        sections.append(f'<p>共 {len(record["signal_dates"])} 个共同信号日期，间隔 {record["nonoverlapping_sample_stride"]} 个交易日。单个单元内标签不重叠。联合探索性区间覆盖 {joint.get("family_size", 0)} 个完整单元；不完整单元不填充、不宣称已校正。</p>')
        sections.append('<table><tr><th>因子</th><th>覆盖率</th><th>市值排名相关</th><th>21 日排名持续性</th></tr>')
        for name, detail in record["signals"].items():
            sections.append(f'<tr><td>{esc(name)}</td><td>{_number(detail["coverage_mean"], True)}</td><td>{_number(detail["size_rank_correlation_mean"])}</td><td>{_number(detail["signal_persistence"]["21"]["mean_rank_autocorrelation"])}</td></tr>')
        sections.append('</table>')
        for name, detail in record["signals"].items():
            sections.append(f'<details><summary>{esc(name)}：持有期与执行延迟</summary><table><tr><th>延迟</th><th>持有期</th><th>平均 Rank IC</th><th>逐项 95% 区间</th><th>联合 95% 区间</th><th>有效日期</th><th>平均配对数量</th></tr>')
            for item in detail["horizon_delay_grid"]:
                ci = item["rank_ic_mean_ci"]
                band = item.get("simultaneous_grid_band")
                simultaneous = f'[{_number(band["low_95"])}, {_number(band["high_95"])}]' if band else "未覆盖"
                sections.append(f'<tr><td>{item["entry_delay_sessions"]}</td><td>{item["holding_sessions"]}</td><td>{_number(item["rank_ic_mean"])}</td><td>[{_number(ci["low_95"])}, {_number(ci["high_95"])}]</td><td>{simultaneous}</td><td>{item["valid_dates"]}</td><td>{_number(item["mean_paired_assets"])}</td></tr>')
            sections.append('</table></details>')
        similar = [pair for pair in record["cross_signal_rank_correlations"]
                   if pair["mean_cross_sectional_rank_correlation"] is not None and abs(pair["mean_cross_sectional_rank_correlation"]) >= 0.9]
        sections.append('<h2>高度相关的信号对（绝对平均相关至少 0.9）</h2><pre>' + esc(json.dumps(similar, ensure_ascii=False, indent=2)) + '</pre>')
    elif kind in {"beta_construction_study", "calendar_characteristic_study", 'momentum_path_study'}:
        calendar = kind == 'calendar_characteristic_study'
        path_study = kind == 'momentum_path_study'
        description = '收益路径与条件动量实验' if path_study else 'MAX/MAX5、特质波动率与固定融合实验' if calendar else 'beta 估计与组合消融'
        count = record.get('universe', {}).get('portfolio_count', record.get('data_identity', {}).get('industry_portfolios', 12))
        sections.append('<p class="banner">' + esc(str(count)) + ' 个美国行业组合上的' + description + '；不等于原论文的个股复现。逐日资金账本不包含底层成分调仓成本或交易容量。</p>')
        sections.append(f'<p>入场：{esc(record["holdout_entry"])}；最后清仓：{esc(record["last_exit"])}。上月末生成信号，下一交易日收盘执行，次月首个交易日收盘再平衡。</p>')
        return_basis = (record.get('data_identity', {}).get('return_representation') or {}).get('basis')
        if return_basis:
            label = {'parsed_source_daily_returns': '直接使用解析后的官方日收益，首行重基后不使用',
                     'price_pct_change': '从总收益价格反推日收益，兼容旧实验口径'}.get(return_basis, return_basis)
            sections.append('<p>日收益口径：' + esc(label) + '。</p>')
        sections.append('<p>预设主要对照：' + esc(record['primary_comparison']) + '；基线：' + esc(record['reference']) + '</p>')
        sections.append('<ul>' + ''.join('<li>' + esc(flag) + '</li>' for flag in record['flags']) + '</ul>')
        sections.append('<div class="scroll"><table><tr><th>组合</th><th>超额 Sharpe</th><th>年化净收益</th><th>日收盘最大回撤</th><th>实际市场 beta</th><th>Sharpe 差联合区间</th></tr>')
        for name, book in record['books'].items():
            m = book['metrics']
            if m is None:
                sections.append('<tr><td>' + esc(name) + '</td><td colspan="5">终止失败：' + esc(json.dumps(book['failure'], ensure_ascii=False)) + '</td></tr>')
                continue
            band = book.get('paired_sharpe_difference')
            interval = f'[{_number(band["simultaneous_low_95"])}, {_number(band["simultaneous_high_95"])}]' if band else ('基线' if name == record['reference'] else '未覆盖')
            sections.append(f'<tr><td>{esc(name)}</td><td>{_number(m["sharpe_excess"])}</td><td>{_number(m["annual_return"], True)}</td><td>{_number(m["daily_close_max_drawdown"], True)}</td><td>{_number(m["realized_market_beta"])}</td><td>{interval}</td></tr>')
        sections.append('</table></div>')
        if calendar:
            sections.append('<h2>开发期对照与留出 IC</h2><p>所有候选固定；开发期结果不参与选优。IC 区间为单独一组联合探索性区间。</p><table><tr><th>组合</th><th>开发期超额 Sharpe</th><th>留出平均 Rank IC</th><th>IC 联合 95% 区间</th></tr>')
            for name, book in record['books'].items():
                dev = record['development']['books'][name]['metrics']
                band = book['rank_ic']['joint_band']
                mean_ic = book['rank_ic'].get('mean_over_valid_periods', band['mean'] if band else None)
                sections.append('<tr><td>' + esc(name) + '</td><td>' + _number(dev['sharpe_excess'] if dev else None) + '</td><td>' + _number(mean_ic) + ' (' + str(book['rank_ic']['valid_periods']) + ' 月)</td><td>' + (f'[{_number(band["low_95"])}, {_number(band["high_95"])}]' if band else '不完整，未覆盖') + '</td></tr>')
            sections.append('</table><details><summary>开发期信号相关性与数据检查</summary><pre>' + esc(json.dumps({'audit': record['input_audit'], 'redundancy': record['development']['rank_redundancy']}, ensure_ascii=False, indent=2)) + '</pre></details>')
        elif path_study:
            sections.append('<h2>预设费用情景</h2><p>每个情景重新运行逐日账本，目标路径不变；表内为超额 Sharpe。无摩擦情景仍计入现金 RF，仅将交易、借券和额外融资费用设为零。</p><table><tr><th>组合</th><th>无摩擦</th><th>基准费用</th><th>压力费用</th></tr>')
            for name in record['books']:
                cells = [record['cost_scenarios'][scenario][name]['metrics'] for scenario in ('frictionless', 'base', 'stress')]
                sections.append('<tr><td>' + esc(name) + '</td>' + ''.join('<td>' + (_number(m['sharpe_excess']) if m else '终止失败') + '</td>' for m in cells) + '</tr>')
            sections.append('</table><h2>连续型与离散型对照</h2>')
            if record.get('numerical_revision_check'):
                sections.append('<details><summary>数值版本差异：同一输入上的旧算法对照</summary><p>比较指标和目标权重；微小浮点差不等于完全相同的组合。结果仅用于核对，不按收益选取算法。</p><pre>' + esc(json.dumps(record['numerical_revision_check'], ensure_ascii=False, indent=2)) + '</pre></details>')
            contrast = [p for p in record['comparisons'] if p['right'] != record['reference']]
            sections.append('<pre>' + esc(json.dumps(contrast, ensure_ascii=False, indent=2)) + '</pre>')
            sections.append('<details><summary>开发期、持仓集中度及算术收益归因</summary><pre>' + esc(json.dumps({'development': record['development'],
                'holdout_summary': {name: {'maximum_absolute_target_weight': max(t['maximum_absolute_weight'] for t in b['target_diagnostics']),
                                           'minimum_long_count': min(t['long_count'] for t in b['target_diagnostics']),
                                           'minimum_short_count': min(t['short_count'] for t in b['target_diagnostics']),
                                           'annualized_mean_attribution': b['annualized_mean_attribution'],
                                           'target_weight_rank_ic': {k: v for k, v in b['target_weight_rank_ic'].items() if k != 'period_values'}}
                                    for name, b in record['books'].items()}}, ensure_ascii=False, indent=2)) + '</pre></details>')
        else:
            sections.append('<h2>排名收缩对照</h2><pre>' + esc(json.dumps(record['shrinkage_rank_identity'], ensure_ascii=False, indent=2)) + '</pre>')
        for name in (record['reference'], record['primary_comparison']):
            if record['books'][name]['metrics'] is not None:
                sections.append('<h2>' + esc(name) + '</h2>' + _curve(record['books'][name]['periods']))
        sections.append('<details><summary>资金账本参数与推断设置</summary><pre>' + esc(json.dumps({'config': record['config'], 'inference': record['inference']}, ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == "volatility_managed_factor_study":
        sections.append('<p class="banner">美国已发表因子收益上的风险管理研究。费用是情景代理；不表示个股 alpha 或可交易净收益。</p>')
        sections.append(f'<p>训练：{esc(record["calibration_first_month"])} — {esc(record["calibration_last_month"])}；留出：{esc(record["holdout_first_month"])} — {esc(record["holdout_last_month"])}。缩放常数在训练期估计后冻结。全部 {record["candidate_count"]} 个预设对照保留，无留出排名选优。</p>')
        sections.append('<p>预设主要对照：' + esc(record["primary_comparison"]) + '</p>')
        sections.append('<ul>' + ''.join('<li>' + esc(flag) + '</li>' for flag in record['flags']) + '</ul>')
        sections.append('<div class="scroll"><table><tr><th>对照</th><th>原因子 Sharpe</th><th>管理后 Sharpe（费用代理）</th><th>Sharpe 差</th><th>全组 95% 差值区间</th><th>最大仓位倍数</th></tr>')
        for name, detail in record['comparisons'].items():
            original = record['reference'][record['candidate_definitions'][name]['factor']]['cost_proxy_adjusted']['excess_sharpe']
            band = detail['paired_sharpe_difference']
            sections.append(f'<tr><td>{esc(name)}</td><td>{_number(original)}</td><td>{_number(detail["holdout_cost_proxy_adjusted"]["excess_sharpe"])}</td><td>{_number(band["difference"])}</td><td>[{_number(band["simultaneous_low_95"])}, {_number(band["simultaneous_high_95"])}]</td><td>{_number(detail["max_multiplier"])}</td></tr>')
        sections.append('</table></div><h2>主要对照与成本敏感性</h2><pre>' + esc(json.dumps(record['comparisons'][record['primary_comparison']], ensure_ascii=False, indent=2)) + '</pre>')
        sections.append('<details><summary>推断设置</summary><pre>' + esc(json.dumps(record['inference'], ensure_ascii=False, indent=2)) + '</pre></details>')
    elif kind == "factor_discovery_experiment":
        selected = record["selected_using_development_only"]
        sections.append(f'<p>数据：{esc(record["provenance"])}<br>固定留出起点：{esc(record["split_date"])}；候选数：{record["candidate_count"]}</p>')
        if record.get("data_kind") == "research_portfolio":
            sections.append('<p class="banner">真实美国行业研究组合实验。组合不等于可直接交易的个股；没有构造虚假的市值/流动性字段。</p>')
        sections.append(f'<h2>开发期选出的研究候选：{esc(selected)}</h2><p>选择规则：{esc(record["selection_rule"])}</p>')
        sections.append("<ul>" + "".join(f"<li>{esc(flag)}</li>" for flag in record["flags"]) + "</ul>")
        sections.append('<h2>候选开发期结果（全部保留）</h2><div class="scroll"><table><tr><th>候选</th><th>选择分数</th><th>多重尝试校正 p</th><th>活跃期数</th></tr>')
        for name, item in record["development"].items():
            sections.append(f'<tr><td>{esc(name)}</td><td>{_number(item["selection_score"])}</td><td>{_number(item["familywise_p"])}</td><td>{item["active_periods"]}</td></tr>')
        sections.append('</table></div><h2>选择冻结后的留出检验</h2>')
        for name, result in record["holdout"].items():
            metrics = result["metrics"]
            sections.append(f'<details open><summary>{esc(name)}</summary><p>净 Sharpe：{_number(metrics["sharpe_zero_rf"])}；累计净收益：{_number(metrics["total_return"], True)}；期数：{metrics["periods"]}</p>{_curve(result["periods"])}</details>')
        sections.append('<h2>区间估计与成本压力测试</h2><pre>' + esc(json.dumps({
            "selected_holdout_mean_ci": record["selected_holdout_mean_ci"],
            "paired_improvement_mean_ci": record["paired_improvement_mean_ci"],
            "cost_sensitivity": record["selected_holdout_cost_sensitivity_bps"]}, ensure_ascii=False, indent=2)) + '</pre>')
    elif "factors" in record:
        sections.append(f'<p>来源：{esc(record["provenance"])}<br>日期：{record["date_start"]} — {record["date_end"]}；'
                        f'证券数：{record["symbols"]}；时间切分：{record["split_date"]}；跨边界窗口已剔除。</p>')
        sections.append('<p>信号收盘后产生 → 下一交易日收盘建仓 → 持有期结束收盘平仓/调仓。目标总敞口至多 1，多空各至多 0.5；持仓上限可能进一步降低敞口。所有版本均保留。</p>')
        sections.append('<div class="scroll"><table><thead><tr><th>因子</th><th>训练 IC</th><th>留出 IC</th><th>留出净 Sharpe</th><th>留出净累计收益</th><th>平均换手</th><th>市值相关</th><th>有效期数</th></tr></thead><tbody>')
        for name, result in record["factors"].items():
            train, test = result["train"]["metrics"], result["holdout"]["metrics"]
            cells = [esc(name), _number(train["rank_ic_mean"]), _number(test["rank_ic_mean"]),
                     _number(test["sharpe_zero_rf"]), _number(test["total_return"], True),
                     _number(test["mean_turnover"]), _number(test["mean_signal_size_rank_corr"]), str(test["active_periods"])]
            sections.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
        sections.append("</tbody></table></div>")
        for name, result in record["factors"].items():
            sections.append(f'<details><summary>{esc(name)}：诊断与留出净值</summary>{_curve(result["holdout"]["periods"])}')
            sections.append("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in result["flags"]) + "</ul></details>")
        sections.append("<h2>固定实验参数</h2><pre>" + esc(json.dumps(record["config"], indent=2)) + "</pre>")
    else:
        sections.append("<pre>" + esc(json.dumps(record, ensure_ascii=False, indent=2)) + "</pre>")
    if record.get("development_data_audit"):
        sections.append(_audit_section(record["development_data_audit"]))
    if record.get("limitations"):
        sections.append("<h2>结果的适用范围</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in record["limitations"]) + "</ul>")
    if catalog:
        sections.append("<h2>美国研究来源与实现差异</h2>")
        for factor in catalog["factors"]:
            sections.append(f'<details><summary>{esc(factor["id"])} · {esc(factor["status"])}</summary><p>{esc(factor["fidelity"])}</p>'
                            f'<p>公式：{esc(factor["formula"] or "待数据条件满足后定义")}</p><p>下一步：{esc(factor["next_experiment"])}</p></details>')
        sections.append("<ul>" + "".join(f'<li><a href="{esc(s["url"], quote=True)}">{esc(s["title"])}</a> — {esc(s["institution"])}</li>' for s in catalog["sources"]) + "</ul>")
    return ('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>digAlpha 研究记录</title><style>body{font:15px/1.65 system-ui,sans-serif;max-width:1200px;margin:32px auto;padding:0 20px;color:#17324a;background:#f8fafc}'
            'h1{font-size:28px}.banner{padding:16px;border-left:4px solid #b56b05;background:#fff2d7}table{border-collapse:collapse;width:100%;background:white;font-size:13px}'
            'td,th{padding:10px;border-bottom:1px solid #dce3eb;text-align:right}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}'
            'details{margin:12px 0;padding:12px;background:white;border:1px solid #dce3eb;border-radius:6px}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere}a{color:#2360aa}</style>'
            '<main>' + "".join(sections) + '</main></html>')


def save_report(store: BoundedStore, record: dict, catalog: dict | None = None, *, namespace=None, json_only=False) -> dict:
    if namespace not in (None,'feed') or (namespace=='feed' and (record.get('kind')!='research_feed_delta' or _PUBLICATION.get() is not None)):
        raise ValueError('Feed report namespace is reserved for standalone research metadata deltas.')
    if json_only and (namespace!='feed' or record.get('schema_version')!=2):
        raise ValueError('JSON-only publication is reserved for schema 2 feed metadata.')
    now = datetime.now(timezone.utc)
    prefix=('feed' if json_only else 'run-feed') if namespace=='feed' else 'run'
    run_id = f"{prefix}-{now.strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    record = {**record, "run_id": run_id, "created_utc": now.isoformat()}
    context = _PUBLICATION.get()
    if context is not None:
        if (('workflow_context' in record and record['workflow_context'] != context)
                or ('implementation_sha256' in record and record['implementation_sha256'] != context['implementation_sha256'])):
            raise ValueError('Report provenance conflicts with its active workflow attempt.')
        record.update(workflow_context=dict(context), implementation_sha256=context['implementation_sha256'])
    record['artifact_publication'] = {'schema_version': 1, 'mode': 'workflow' if context is not None else 'standalone'}
    if catalog:
        # Freeze cards/source URLs alongside results so later edits do not change provenance.
        record["catalog_snapshot"] = catalog
    # HTML is the reading view. Compact JSON preserves full precision/history
    # without repeatedly storing whitespace across thousands of period records.
    document = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = '' if json_only else render_report(record, catalog)
    if max(len(document.encode("utf-8")), len(page.encode("utf-8"))) > 2 * 1024**2:
        raise ValueError("Report exceeds 2 MiB per artifact; reduce the experiment size.")
    artifacts={f'{run_id}.json':document}
    if not json_only: artifacts[f'{run_id}.html']=page
    from .research_budget import KINDS
    if record['kind'] in KINDS: store.write_bundle(artifacts,collection=True)
    else: store.write_bundle(artifacts)
    return {"json": str(store.root / f"{run_id}.json"), "html": None if json_only else str(store.root / f"{run_id}.html"),
            "storage_bytes": store.usage_bytes()}
