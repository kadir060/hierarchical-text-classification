"""Download Turkish news from TRT Haber (monthly archive) and Anadolu Ajansı (last days only).

robots.txt is checked before every request, each host gets at most one request per second and
only extracted text and metadata are stored. Rerun a command to continue where it stopped.
"""
import argparse
import gzip
import html
import json
import random
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit

AGENT = 'htc-research-crawler/0.1 (university course project on text classification, non-commercial)'
INTERVAL = 1.0
LINKED_DATA = re.compile(r'<script[^>]+application/ld\+json[^>]*>(.*?)</script>', re.S | re.I)


class Client:
    def __init__(self):
        self.last, self.robots = {}, {}

    def request(self, url):
        host = urlsplit(url).netloc
        time.sleep(max(0, self.last.get(host, 0) + INTERVAL - time.monotonic()))
        self.last[host] = time.monotonic()
        request = urllib.request.Request(url, headers={'User-Agent': AGENT, 'Accept-Encoding': 'gzip'})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                body = response.read()
                body = gzip.decompress(body) if body[:2] == b'\x1f\x8b' else body
                return response.status, response.geturl(), body.decode('utf-8', 'replace')
        except urllib.error.HTTPError as error:
            return error.code, url, ''
        except OSError:
            return -1, url, ''

    def allowed(self, url):
        host = urlsplit(url).netloc
        if host not in self.robots:
            status, _, text = self.request(f'https://{host}/robots.txt')
            if status not in (200, 404):
                raise RuntimeError(f'Cannot read robots.txt of {host} (status {status})')
            self.robots[host] = urllib.robotparser.RobotFileParser()
            self.robots[host].parse(text.splitlines())
        return self.robots[host].can_fetch(AGENT, url)

    def get(self, url, tries=3):
        """Return (status, final URL, text). Status -2 means that robots.txt forbids the URL."""
        if not self.allowed(url):
            return -2, url, ''
        for attempt in range(1, tries + 1):
            result = self.request(url)
            if result[0] not in (-1, 429, 503):
                break
            if attempt < tries:
                time.sleep(10 * attempt)
        return result


def links(xml):
    return [html.unescape(u) for u in re.findall(r'<loc>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</loc>', xml)]


def fields(value, found):
    """Collect the first value of every wanted key in nested JSON-LD."""
    if isinstance(value, dict):
        for key in ('articleSection', 'keywords', 'headline', 'datePublished'):
            if key in value:
                found.setdefault(key, value[key])
    for child in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
        fields(child, found)
    return found


def extract(page, url):
    import trafilatura
    found = {}
    for block in LINKED_DATA.findall(page):
        try:
            fields(json.loads(block, strict=False), found)
        except ValueError:
            continue
    def items(value):
        value = value.split(',') if isinstance(value, str) else value or []
        return [str(x).strip() for x in value if str(x).strip()]
    text = trafilatura.extract(page, url=url, include_comments=False, include_tables=False) or ''
    return dict(title=html.unescape(str(found.get('headline') or '')).strip(), text=text.strip(),
                date=found.get('datePublished'), section=items(found.get('articleSection')),
                keywords=items(found.get('keywords')))


def trt(client, oldest):
    """Yield article links from the newest month back to oldest (YYYY-MM), newest article first."""
    index = client.get('https://www.trthaber.com/sitemaps/news.xml')[2]
    months = sorted({m for u in links(index) for m in re.findall(r'news-(\d{4}-\d\d)', u)}, reverse=True)
    for month in months:
        if month < oldest:
            break
        found = {u: int(m[1]) for u in links(client.get(f'https://www.trthaber.com/sitemaps/news-{month}.xml')[2])
                 if '/haber/' in u and (m := re.search(r'-(\d+)\.html$', u))}
        print(month, len(found), 'articles', flush=True)
        yield from ((u, 'tr') for u in sorted(found, key=found.get, reverse=True))


def aa(client, _):
    """Yield the Turkish and English links of the last days in random order."""
    found = [(u, lang) for lang in ('tr', 'en') for u in links(client.get(f'https://www.aa.com.tr/{lang}/SiteMap/News')[2])
             if f'/{lang}/' in u and re.search(r'/\d+$', u)]
    random.Random(42).shuffle(found)
    return found


def crawl(client, found, out, deadline=None, limit=None):
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with out.open(encoding='utf-8') as stream:
            done = {json.loads(line)['url'] for line in stream if line.strip()}
    count = errors = 0
    with out.open('a', encoding='utf-8') as stream:
        for url, language in found:
            if url in done:
                continue
            if (deadline and time.time() >= deadline) or (limit and count >= limit):
                break
            status, final, page = client.get(url)
            row = dict(url=url, final_url=final, status=status, site_lang=language)
            if status == 200:
                row.update(extract(page, final))
            errors += status != 200
            count += 1
            print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
            if count % 500 == 0:
                print(count, 'pages', errors, 'errors', flush=True)
            if errors >= 30 and errors > count / 2:
                raise RuntimeError('Too many errors')
    return count, errors


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=['trt_haber', 'aa'])
    parser.add_argument('--oldest', default='2021-12', help='Last TRT month. Older pages carry no keywords')
    parser.add_argument('--until', help='Local stop time HH:MM')
    parser.add_argument('--limit', type=int, help='Maximum number of new pages')
    args = parser.parse_args()
    stop = None
    if args.until:
        now = datetime.now()
        stop = datetime.combine(now.date(), datetime.strptime(args.until, '%H:%M').time())
        stop = (stop if stop > now else stop + timedelta(days=1)).timestamp()
    client = Client()
    found = (trt if args.name == 'trt_haber' else aa)(client, args.oldest)
    print(*crawl(client, found, Path('data/raw')/args.name/'crawl.jsonl', stop, args.limit), '(pages, errors)')
