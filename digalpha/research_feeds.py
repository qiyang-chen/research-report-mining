"""Official U.S. research RSS metadata and explicit, non-LLM review hints."""
from datetime import timezone
from email.utils import parsedate_to_datetime
import hashlib
from html.parser import HTMLParser
import json
import re
from urllib.parse import urlsplit, urlunsplit
from xml.etree import ElementTree as ET

MAX_RESPONSE = 512 * 1024
MAX_ITEMS = 100
FEEDS = {
    'nber_ap': {'title':'NBER Asset Pricing', 'publisher':'National Bureau of Economic Research, United States',
                'url':'https://back.nber.org/rss/newap.xml', 'host':'www.nber.org', 'path':r'/papers/w[0-9]+'},
    'nber_cf': {'title':'NBER Corporate Finance', 'publisher':'National Bureau of Economic Research, United States',
                'url':'https://back.nber.org/rss/newcf.xml', 'host':'www.nber.org', 'path':r'/papers/w[0-9]+'},
    'fed_feds': {'title':'Federal Reserve FEDS', 'publisher':'Federal Reserve Board, United States',
                 'url':'https://www.federalreserve.gov/feeds/feds.xml', 'host':'www.federalreserve.gov',
                 'path':r'/econres(?:data)?/feds/[A-Za-z0-9_./-]+(?:\.htm|\.html|\.pdf)'},
}
KEYWORDS = {'momentum':('momentum','reversal'), 'value_quality':('value premium','profitability','book-to-market'),
            'risk':('volatility','beta','risk premium'), 'liquidity':('liquidity','illiquidity','transaction costs'),
            'asset_pricing':('asset pricing','stock returns','equity returns','cross-sectional','factor model')}
MARKET_SCOPE='Not verified from original paper; U.S. publisher does not imply a U.S. stock universe.'


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class _Text(HTMLParser):
    def __init__(self): super().__init__(convert_charrefs=True); self.parts=[]; self.hidden=0
    def handle_starttag(self,tag,attrs):
        if tag in {'script','style'}: self.hidden+=1
        elif tag in {'br','p','div','li'}: self.parts.append(' ')
    def handle_endtag(self,tag):
        if tag in {'script','style'}: self.hidden=max(0,self.hidden-1)
        elif tag in {'p','div','li'}: self.parts.append(' ')
    def handle_data(self,data):
        if not self.hidden: self.parts.append(data)


def plain_text(value):
    parser=_Text(); parser.feed(value or ''); parser.close()
    return ' '.join(''.join(parser.parts).split())


def canonical_url(url,feed_id):
    if feed_id not in FEEDS or not isinstance(url,str) or len(url)>2048:
        raise ValueError('Unknown feed or invalid paper URL.')
    parsed=urlsplit(url.strip()); source=FEEDS[feed_id]
    if (parsed.scheme not in {'http','https'} or parsed.username or parsed.password
            or parsed.port is not None or parsed.hostname!=source['host']
            or not re.fullmatch(source['path'],parsed.path) or '..' in parsed.path.split('/')):
        raise ValueError('Paper link must be on the official publisher allowlist.')
    return urlunsplit(('https',source['host'],parsed.path,'',''))


def review_hints(title,summary):
    text=(title+' '+summary).casefold(); matched={}
    for family,terms in KEYWORDS.items():
        hits=[term for term in terms if re.search(r'(?<!\w)'+re.escape(term)+r'(?!\w)',text)]
        if hits: matched[family]=hits
    return {'rule_version':1,'matched_terms':matched,'priority':'factor_related_review' if matched else 'general_research',
            'status':'unreviewed','formula':None,'data_requirements_confirmed':False,
            'basis':'Literal keywords in title/retained abstract only; not paper understanding or evidence of returns.',
            'required_manual_checks':['Original formula and page/section','Signal direction and formation window',
                                      'Point-in-time data availability and universe','Costs, baseline and evaluation protocol']}


def publication_time(value):
    if value:
        try:
            parsed=parsedate_to_datetime(value)
            if parsed.tzinfo is not None: return parsed.astimezone(timezone.utc).isoformat()
        except (ValueError,TypeError,OverflowError): pass
    return None


def parse_feed(payload,feed_id):
    if feed_id not in FEEDS or not isinstance(payload,bytes) or not 0<len(payload)<=MAX_RESPONSE:
        raise ValueError('Unknown or oversized research feed.')
    text=payload.decode('utf-8-sig')
    if '\x00' in text or re.search(r'<!\s*(?:DOCTYPE|ENTITY)',text,re.I):
        raise ValueError('Feed DTD/entity declarations and non-UTF8 encodings are forbidden.')
    try: root=ET.fromstring(text)
    except ET.ParseError as exc: raise ValueError('Invalid research RSS XML.') from exc
    if root.tag!='rss' or len(root.findall('channel'))!=1:
        raise ValueError('Expected one RSS channel.')
    items=root.findall('./channel/item')
    if len(items)>MAX_ITEMS: raise ValueError('Research feed must contain at most 100 items.')
    papers={}
    for item in items:
        if any(len(item.findall(field))>1 for field in ('title','link','author','description','pubDate')):
            raise ValueError('Ambiguous duplicate RSS field.')
        title=plain_text(item.findtext('title')); url=canonical_url(item.findtext('link'),feed_id)
        if not 1<=len(title)<=1000: raise ValueError('Invalid paper title length.')
        authors=plain_text(item.findtext('author') or item.findtext('{http://purl.org/dc/elements/1.1/}creator'))
        if not authors and feed_id.startswith('nber_') and ' -- by ' in title:
            title,authors=title.split(' -- by ',1)
        if not title.strip() or len(authors)>1000: raise ValueError('Invalid title or author field length.')
        summary=plain_text(item.findtext('description'))
        published=plain_text(item.findtext('pubDate'))
        if len(published)>120: raise ValueError('Invalid publication date length.')
        entry={'paper_id':'paper_'+hashlib.sha256(url.encode()).hexdigest()[:24], 'title':title, 'authors':authors,
               'url':url,'published_text':published,'published_utc':publication_time(published),'summary_excerpt':summary[:1800],
               'summary_characters':len(summary),'summary_truncated':len(summary)>1800,
               'summary_sha256':hashlib.sha256(summary.encode()).hexdigest(),
               'market_scope':MARKET_SCOPE}
        entry['review']=review_hints(entry['title'],entry['summary_excerpt'])
        identifier=entry['paper_id']
        if identifier in papers and papers[identifier]!=entry:
            raise ValueError('Conflicting duplicate paper within the same feed.')
        papers[identifier]=entry
    return [papers[key] for key in sorted(papers)]


def validate_entry(entry,feed_id):
    fields={'paper_id','title','authors','url','published_text','published_utc','summary_excerpt',
            'summary_characters','summary_truncated','summary_sha256','market_scope','review'}
    if not isinstance(entry,dict) or set(entry)!=fields: raise ValueError('Invalid saved paper schema.')
    url=canonical_url(entry['url'],feed_id)
    if url!=entry['url'] or entry['paper_id']!='paper_'+hashlib.sha256(url.encode()).hexdigest()[:24]:
        raise ValueError('Saved paper identity differs from its official URL.')
    for field,minimum,maximum in (('title',1,1000),('authors',0,1000),('published_text',0,120),
                                  ('summary_excerpt',0,1800),('market_scope',1,200)):
        if not isinstance(entry[field],str) or not minimum<=len(entry[field])<=maximum:
            raise ValueError('Invalid saved paper text field.')
    if (type(entry['summary_characters']) is not int or not len(entry['summary_excerpt'])<=entry['summary_characters']<=MAX_RESPONSE
            or len(entry['summary_excerpt'])!=min(1800,entry['summary_characters'])
            or type(entry['summary_truncated']) is not bool
            or entry['summary_truncated']!=(entry['summary_characters']>1800)
            or not isinstance(entry['summary_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',entry['summary_sha256'])
            or entry['review']!=review_hints(entry['title'],entry['summary_excerpt']) or entry['market_scope']!=MARKET_SCOPE):
        raise ValueError('Invalid saved abstract or review hints.')
    if not entry['summary_truncated'] and entry['summary_sha256']!=hashlib.sha256(entry['summary_excerpt'].encode()).hexdigest():
        raise ValueError('Saved abstract hash mismatch.')
    if entry['published_utc']!=publication_time(entry['published_text']):
        raise ValueError('Paper publication time differs from its source date.')
    return entry
