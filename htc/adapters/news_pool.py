"""Clean crawled TRT Haber and Anadolu Ajansı pages into unlabeled article pools.

The pools hold no category paths. Add reviewed paths to the TRT rows and save them as
articles.jsonl to import them with htc.adapters.news.
"""
import argparse
import hashlib
import html
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from htc.datasets import require

HOSTS = dict(trt_haber='www.trthaber.com', aa='www.aa.com.tr')
MIN_WORDS = 20
TRT_DATE = re.compile(r'(,?\s*\d\d\.\d\d\.\d{4} \d\d:\d\d\s*)+')
AA_DATE = re.compile(r'\d\d \w+ \d{4}\s*•\s*(Güncelleme|Update)\b.*')
CREDIT = re.compile(r'\[Foto[gğ]raf.*\]|(Fotoğraf|Kaynak|Photo) ?: ?.{0,60}')
AA_NOTICES = ('Anadolu Ajansı web sitesinde, AA Haber Akış Sistemi', 'Bu haberde bir hata mı var?',
              "Ombudsman'a Ulaş", 'Haberi Paylaş', 'is_there_an_error', 'news_share_description', 'contact_the_ombudsman')
LEFTOVERS = {'Radyo Frekanslarımız', 'Yükleniyor lütfen bekleyiniz', 'Sıradaki Haber', 'İçerik bulunamadı',
             'Ana içeriğe atla'}


def plain(line):
    return re.sub(r'^(-\s*)+', '', line).strip()


def clean_trt(lines, title):
    """Some pages were extracted with the site menu before and the next headline after the article."""
    bare = [plain(line) for line in lines]
    if 'Radyo Frekanslarımız' in bare:
        start = bare.index('Çerez Politikası', bare.index('Radyo Frekanslarımız')) + 1
        end = bare.index('Sıradaki Haber', start) if 'Sıradaki Haber' in bare[start:] else len(bare)
        if 'ETİKETLER' in bare[start:end]:
            end = bare.index('ETİKETLER', start)
        lines = lines[start:end]
        # The section name, source and date stand above the text. The section would leak the label.
        dates = [i for i, line in enumerate(lines[:8]) if TRT_DATE.fullmatch(line)]
        lines = lines[dates[-1] + 1:] if dates else []
    elif len(lines) > 1 and lines[0].startswith('KAYNAK') and TRT_DATE.fullmatch(lines[1]):
        lines = lines[2:]
    return lines[1:] if lines and lines[0] == title else lines


def clean_aa(lines, title):
    """Drop the headline, summary and byline above the date, and the site notices."""
    dates = [i for i, line in enumerate(lines[:12]) if AA_DATE.fullmatch(line)]
    if dates:
        lines = lines[dates[-1] + 1:]
    return [line for line in lines if not line.startswith(AA_NOTICES) and not
            (line.isupper() and len(line.split()) <= 3)]


def article(row, name):
    """Return (record, None) or (None, reason)."""
    if row['status'] != 200:
        return None, 'http_error'
    if urlsplit(row['final_url']).netloc != HOSTS[name]:
        return None, 'not_an_article'
    if not row.get('date'):
        return None, 'no_date'
    # Some titles and keywords were escaped twice at the source.
    title = html.unescape(html.unescape(row['title'])).strip()
    lines = [line.strip() for line in row['text'].splitlines() if line.strip()]
    lines = (clean_trt if name == 'trt_haber' else clean_aa)(lines, title)
    lines = [line for line in lines if not CREDIT.fullmatch(line)]
    if LEFTOVERS & {plain(line) for line in lines}:
        return None, 'site_menu'
    body = '\n'.join(lines)
    if len(body.split()) < MIN_WORDS:
        return None, 'too_short'
    number = re.search(r'(\d+)(?:\.html)?/?$', row['url'])
    require(number, f"No article ID in {row['url']}")
    return dict(id=number[1], title=title, text=body, language=row['site_lang'],
                metadata=dict(url=row['url'], published_at=row['date'], section=row.get('section') or [],
                              keywords=[html.unescape(html.unescape(k)) for k in row.get('keywords') or []])), None


def published(row):
    return datetime.fromisoformat(row['metadata']['published_at']).replace(tzinfo=None)


def pool(rows, name):
    """Clean, sort by time and keep the earliest copy of each text."""
    stats, kept, seen = Counter(), [], set()
    for row in rows:
        stats['crawled'] += 1
        record, reason = article(row, name)
        if reason:
            stats[reason] += 1
        else:
            kept.append(record)
    result, ids = [], set()
    for record in sorted(kept, key=lambda r: (published(r), int(r['id']))):
        key = hashlib.sha256(' '.join(record['text'].casefold().split()).encode()).digest()
        if key in seen or record['id'] in ids:
            stats['duplicate'] += 1
            continue
        seen.add(key)
        ids.add(record['id'])
        result.append(record)
    if name == 'trt_haber':
        # Split by time so that reports of one event rarely reach both training and test.
        for i, record in enumerate(result):
            share = i / len(result)
            record['split'] = 'train' if share < .8 else 'development' if share < .9 else 'test'
            stats[record['split']] += 1
    stats['kept'] = len(result)
    return result, stats


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name', choices=list(HOSTS))
    args = parser.parse_args()
    raw = Path('data/raw')/args.name
    require(not (raw/'unlabeled.jsonl').exists(), 'Output already exists')
    with (raw/'crawl.jsonl').open(encoding='utf-8') as stream:
        records, counts = pool((json.loads(line) for line in stream if line.strip()), args.name)
    with (raw/'unlabeled.jsonl').open('w', encoding='utf-8') as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    print(dict(counts))
