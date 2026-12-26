"""Read new documents from news and academic providers.

robots.txt is checked before every article and each host gets at most one request per second.
"""
import re
import threading
import time
import urllib.parse
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass

AGENT = 'htc-course-app/0.1 (university text classification project)'
LIMIT = 5_000_000


@dataclass(frozen=True)
class Provider:
    key: str
    name: str
    feed: str
    dataset: str        # label space used for its documents
    body: str | None    # CSS selector of the article text, or None if the feed holds the text


PROVIDERS = {p.key: p for p in (
    Provider('trt', 'TRT Haber', 'https://www.trthaber.com/sondakika.rss', 'interpress', 'div.news-content'),
    Provider('aa', 'Anadolu Ajansı', 'https://www.aa.com.tr/tr/rss/default?cat=guncel', 'interpress', 'div.prose'),
    Provider('arxiv', 'arXiv', 'https://export.arxiv.org/api/query?search_query=cat:cs.*'
             '&sortBy=submittedDate&sortOrder=descending&max_results=25', 'wos_supervised', None),
)}


class Client:
    def __init__(self, interval=1.0):
        self.interval, self.last, self.robots, self.lock = interval, {}, {}, threading.Lock()

    def get(self, url):
        host = urllib.parse.urlsplit(url).netloc
        with self.lock:
            time.sleep(max(0, self.last.get(host, 0) + self.interval - time.monotonic()))
            request = urllib.request.Request(url, headers={'User-Agent': AGENT})
            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    return response.read(LIMIT)
            finally:
                self.last[host] = time.monotonic()

    def allowed(self, url):
        parts = urllib.parse.urlsplit(url)
        if parts.netloc not in self.robots:
            rules = urllib.robotparser.RobotFileParser()
            rules.parse(self.get(f'{parts.scheme}://{parts.netloc}/robots.txt').decode('utf-8', 'replace').splitlines())
            self.robots[parts.netloc] = rules
        return self.robots[parts.netloc].can_fetch(AGENT, url)


def squeeze(text):
    return ' '.join((text or '').split())


def entries(raw):
    """Read RSS items or Atom entries as dicts with url, title and text."""
    if b'<!ENTITY' in raw or b'<!DOCTYPE' in raw[:2000]:
        raise ValueError('Feed declares entities')
    root = ElementTree.fromstring(raw)
    atom = '{http://www.w3.org/2005/Atom}'
    found = [(i.findtext('link'), i.findtext('title'), i.findtext('description')) for i in root.iter('item')]
    found += [(i.findtext(atom + 'id'), i.findtext(atom + 'title'), i.findtext(atom + 'summary'))
              for i in root.iter(atom + 'entry')]
    return [dict(url=re.sub('^http:', 'https:', squeeze(url)), title=squeeze(title), text=squeeze(re.sub('<[^>]+>', ' ', text or '')))
            for url, title, text in found if url and title]


def article(raw, selector):
    from bs4 import BeautifulSoup
    box = BeautifulSoup(raw, 'html.parser').select_one(selector)
    paragraphs = [squeeze(p.get_text(' ')) for p in box.find_all('p')] if box else []
    return '\n'.join(p for p in paragraphs if p)


def same_site(url, feed):
    """Follow article links only within the provider's own https site."""
    a, b = urllib.parse.urlsplit(url), urllib.parse.urlsplit(feed)
    return a.scheme == 'https' and a.netloc == b.netloc


def fresh(provider, client, seen, limit):
    """Yield up to limit unseen documents with their full text."""
    count = 0
    for item in entries(client.get(provider.feed)):
        if count >= limit:
            break
        if seen(item['url']):
            continue
        if provider.body:
            if not same_site(item['url'], provider.feed) or not client.allowed(item['url']):
                continue
            full = article(client.get(item['url']), provider.body)
            item['text'] = full if len(full) > len(item['text']) else item['text']
        if item['text']:
            count += 1
            yield item
