import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from htc.adapters import news_crawl, rcv1_topics
from htc.adapters.news import convert
from htc.adapters.news_pool import article, pool
from htc.datasets import load_dataset

BODY = 'Meteoroloji uyardı. ' + ' '.join(f'kelime{i}' for i in range(25))


def row(number, text, **changes):
    url = f'https://www.trthaber.com/haber/gundem/baslik-{number}.html'
    return dict(dict(url=url, final_url=url, status=200, site_lang='tr', title='Ba&amp;#351;lık', text=text,
                     date=f'2026-01-{number:02d}T10:00:00+03:00', section=['Gündem'], keywords=['a&#039;b']), **changes)


class Pool(unittest.TestCase):
    def test_trt_page_with_site_menu(self):
        for bullet in ('- - ', ''):
            page = '\n'.join(['-0.5ºC', 'Ankara', '- Adana', bullet + 'Radyo Frekanslarımız',
                              bullet + 'Çerez Politikası', 'Gündem', 'AA', '07.10.2026 11:53', ', 07.10.2026 12:00',
                              'Başlık', '[Fotoğraf: AA]', BODY, '- madde', 'ETİKETLER', 'Hava', 'Sıradaki Haber',
                              'Başka haber', 'Yükleniyor lütfen bekleyiniz'])
            found, reason = article(row(1, page), 'trt_haber')
            self.assertIsNone(reason)
            self.assertEqual(found['text'], BODY + '\n- madde')
            self.assertEqual((found['title'], found['metadata']['keywords']), ('Başlık', ["a'b"]))

    def test_trt_source_line(self):
        page = '\n'.join(['KAYNAKAA HABER GİRİŞ', '26.12.2024 16:15 , 26.12.2024 16:17', 'Başlık', BODY])
        self.assertEqual(article(row(1, page), 'trt_haber')[0]['text'], BODY)

    def test_labeled_pool_imports(self):
        found, _ = pool([row(i, f'{BODY} {i}') for i in range(1, 11)], 'trt_haber')
        nodes = [dict(id=i, name=str(i), parents=[i - 1] if i else []) for i in range(3)]
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/'articles.jsonl'
            source.write_text('\n'.join(json.dumps(dict(r, paths=[[0, 1, 2]])) for r in found), encoding='utf-8')
            convert(source, Path(tmp)/'out', 'trt_haber', nodes)
            data = load_dataset(Path(tmp)/'out')
        self.assertEqual({k: len(v) for k, v in data.splits.items()}, dict(train=8, development=1, test=1))

    def test_aa_header_and_notices(self):
        page = '\n'.join(['Özet', 'Muhabir', '06 Aralık 2026•Güncelleme: 07 Aralık 2026', 'İSTANBUL', BODY, 'Haberi Paylaş'])
        url = 'https://www.aa.com.tr/tr/gundem/baslik/42'
        self.assertEqual(article(row(1, page, url=url, final_url=url), 'aa')[0]['text'], BODY)

    def test_rejected_pages(self):
        for changes, reason in ((dict(status=502), 'http_error'), (dict(date=None), 'no_date'),
                                (dict(text='Kısa'), 'too_short'), (dict(text=BODY + '\nSıradaki Haber'), 'site_menu'),
                                (dict(final_url='https://interaktif.trthaber.com/x'), 'not_an_article')):
            self.assertEqual(article(row(1, BODY, **changes) if 'text' not in changes else row(1, **changes),
                                     'trt_haber'), (None, reason))

    def test_split_by_time_without_duplicates(self):
        rows = [row(i, f'{BODY} {i}') for i in range(10, 0, -1)] + [row(20, BODY.upper().replace('İ', 'i') + ' 1'), row(21, f'{BODY}  3')]
        found, stats = pool(rows, 'trt_haber')
        self.assertEqual([r['id'] for r in found][:10], [str(i) for i in range(1, 11)])
        self.assertGreaterEqual(stats['duplicate'], 1)
        order = [r['split'] for r in found]
        self.assertEqual(order, sorted(order, key=['train', 'development', 'test'].index))


class Crawl(unittest.TestCase):
    def test_resume_and_robots(self):
        class Fake(news_crawl.Client):
            def request(self, url):
                if url.endswith('robots.txt'):
                    return 200, url, 'User-agent: *\nDisallow: /private/'
                self.asked.append(url)
                return 404, url, ''
        client = Fake()
        client.asked = []
        found = [(f'https://x.test/{p}', 'tr') for p in ('a', 'private/b', 'c')]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/'crawl.jsonl'
            self.assertEqual(news_crawl.crawl(client, found, out, limit=2), (2, 2))
            self.assertEqual(news_crawl.crawl(client, found, out), (1, 1))
            self.assertEqual([json.loads(line)['status'] for line in out.read_text().splitlines()], [404, -2, 404])
        self.assertEqual(client.asked, ['https://x.test/a', 'https://x.test/c'])

    def test_links_and_linked_data(self):
        self.assertEqual(news_crawl.links('<loc><![CDATA[https://a/?x=1&amp;y=2]]></loc>'), ['https://a/?x=1&y=2'])
        self.assertEqual(news_crawl.fields({'@graph': [{'headline': 'A'}, {'headline': 'B', 'keywords': 'k'}]}, {}),
                         dict(headline='A', keywords='k'))


class Topics(unittest.TestCase):
    def test_hierarchy(self):
        line = 'parent: {}    child: {}    child-description: {}\n'
        good = rcv1_topics.hierarchy(line.format('None', 'Root', 'No') + line.format('Root', 'CCAT', 'CORPORATE')
                                     + line.format('CCAT', 'C15', 'PERFORMANCE') + line.format('C15', 'C151', 'ACCOUNTS'))
        self.assertEqual(good['C151'], ('C15', 'ACCOUNTS'))
        rcv1_topics.verify(good)
        with self.assertRaises(ValueError):
            rcv1_topics.verify({'C151': ('CCAT', '')})
        self.assertEqual([rcv1_topics.split(i) for i in ('26150', '26151')], ['train', 'test'])
