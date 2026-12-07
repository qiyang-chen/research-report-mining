"""Readable metadata inbox; never present keyword hints as extracted formulas."""
from html import escape


def render_feed_view(record):
    delta=record['kind']=='research_feed_delta'
    if delta:
        rows=[{'paper':item,'sources':[{'feed_id':record['feed_id']}]} for item in record['upserts']]
        heading='研究订阅更新：'+record['feed']['title']
        detail='本次新增 '+str(record['counts']['added'])+'，修订 '+str(record['counts']['revised'])+'，未变化 '+str(record['counts']['unchanged'])+'。'
    else:
        rows=record['entries']; heading='研报待审阅队列'
        detail='保留 '+str(record['total_unique_papers'])+' 篇，关键词相关 '+str(record['factor_related_review_count'])+' 篇，本页显示 '+str(record['shown'])+' 篇。'
    parts=['<h2>'+escape(heading)+'</h2><p>'+escape(detail)+'</p>',
           '<p class="banner">只保存订阅元数据和摘要片段；未下载 PDF，未自动提取公式，未调用 LLM。关键词只帮助安排人工阅读，不证明论文适用或因子有效。</p>']
    for row in rows:
        paper=row['paper']; review=paper['review']
        terms=[term for values in review['matched_terms'].values() for term in values]
        parts.append('<details><summary>'+escape(paper['title'])+'</summary><p><a href="'+escape(paper['url'],quote=True)+'" rel="noopener noreferrer">出版机构原文入口</a></p>')
        parts.append('<p>来源：'+escape(', '.join(source['feed_id'] for source in row['sources']))+'；作者：'+escape(paper['authors'] or '源未提供')+'；发布日期：'+escape(paper['published_utc'] or paper['published_text'] or '源未提供，不以采集时间替代')+'</p>')
        parts.append('<p>'+escape(paper['summary_excerpt'] or '没有摘要')+'</p>')
        if paper['summary_truncated']: parts.append('<p>摘要已按长度截取，完整内容请查看原文。</p>')
        parts.append('<p>匹配词：'+escape(', '.join(terms) or '未命中固定词表，仍保留待审阅')+'。</p><ul>')
        parts.extend('<li>'+escape(item)+'</li>' for item in review['required_manual_checks'])
        parts.append('</ul><p>公式：尚未核对；数据要求：尚未确认；市场适用范围：尚未确认。</p></details>')
    return ''.join(parts)
