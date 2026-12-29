"""SQLite storage for predictions and user feedback."""
import json
import sqlite3
import threading
from collections import Counter
from datetime import datetime, timezone

EXCERPT = 280
SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY, created TEXT NOT NULL, source TEXT NOT NULL, url TEXT, title TEXT,
  excerpt TEXT NOT NULL, text TEXT, words INTEGER NOT NULL, dataset TEXT NOT NULL, model TEXT NOT NULL,
  path TEXT NOT NULL, names TEXT NOT NULL, confidence REAL NOT NULL, milliseconds INTEGER NOT NULL,
  UNIQUE(url, model));
CREATE TABLE IF NOT EXISTS feedback(
  prediction INTEGER PRIMARY KEY REFERENCES predictions(id), created TEXT NOT NULL,
  correct INTEGER NOT NULL, path TEXT, names TEXT, note TEXT);
CREATE TABLE IF NOT EXISTS calls(day TEXT PRIMARY KEY, count INTEGER NOT NULL);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Store:
    def __init__(self, file):
        self.db = sqlite3.connect(file, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.db.executescript(SCHEMA)
        columns = {r['name'] for r in self.db.execute('PRAGMA table_info(predictions)')}
        with self.db:
            for field in ('policy', 'llm'):
                if field not in columns:
                    self.db.execute(f'ALTER TABLE predictions ADD COLUMN {field} TEXT')

    def add(self, result, dataset, text, source='manual', url=None, title=None, save_text=False):
        """Provider articles are copyrighted, so only an excerpt of them is stored."""
        private = source == 'manual' and not save_text
        with self.lock, self.db:
            cursor = self.db.execute(
                'INSERT OR IGNORE INTO predictions(created,source,url,title,excerpt,text,words,dataset,model,'
                'path,names,confidence,milliseconds,policy,llm) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                (now(), source, url, None if private else title, '' if private else text[:EXCERPT],
                 text if source == 'manual' and save_text else None,
                 len(text.split()), dataset, result['model'], json.dumps(result['path']),
                 json.dumps(result['names'], ensure_ascii=False), result['confidence'], result['milliseconds'],
                 result.get('policy'), result.get('llm')))
            return cursor.lastrowid if cursor.rowcount else None

    def clear_manual(self):
        with self.lock, self.db:
            self.db.execute("DELETE FROM feedback WHERE prediction IN (SELECT id FROM predictions WHERE source='manual')")
            return self.db.execute("DELETE FROM predictions WHERE source='manual'").rowcount

    def calls_today(self):
        with self.lock:
            row = self.db.execute('SELECT count FROM calls WHERE day=?', (now()[:10],)).fetchone()
        return row[0] if row else 0

    def take_call(self, limit):
        """Count one language model call (UTC day). False when the limit is reached."""
        with self.lock, self.db:
            day = now()[:10]
            self.db.execute('INSERT OR IGNORE INTO calls VALUES(?,0)', (day,))
            return self.db.execute('UPDATE calls SET count=count+1 WHERE day=? AND count<?', (day, limit)).rowcount == 1

    def known(self, url, model):
        with self.lock:
            return bool(self.db.execute('SELECT 1 FROM predictions WHERE url=? AND model=?', (url, model)).fetchone())

    def get(self, key):
        with self.lock:
            return self.db.execute('SELECT * FROM predictions WHERE id=?', (key,)).fetchone()

    def rate(self, key, correct, path=None, names=None, note=None):
        with self.lock, self.db:
            self.db.execute('INSERT OR REPLACE INTO feedback VALUES(?,?,?,?,?,?)',
                            (key, now(), int(correct), json.dumps(path) if path else None,
                             json.dumps(names, ensure_ascii=False) if names else None, note))

    def rows(self, source=None, model=None, since=None, limit=None):
        """Newest first. source 'news' means every provider."""
        query = ('SELECT p.*, f.correct, f.path AS gold, f.names AS gold_names, f.note FROM predictions p '
                 'LEFT JOIN feedback f ON f.prediction=p.id WHERE 1')
        values = []
        if source == 'news':
            query += " AND p.source<>'manual'"
        elif source:
            query, values = query + ' AND p.source=?', [*values, source]
        if model:
            query, values = query + ' AND p.model=?', [*values, model]
        if since:
            query, values = query + ' AND p.created>=?', [*values, since]
        query += ' ORDER BY p.id DESC'
        if limit:
            query, values = query + ' LIMIT ?', [*values, limit]
        with self.lock:
            found = self.db.execute(query, values).fetchall()
        result = []
        for row in found:
            item = dict(row)
            for key in ('path', 'names', 'gold', 'gold_names'):
                item[key] = json.loads(item[key]) if item[key] else None
            result.append(item)
        return result


def analytics(rows):
    """Summaries for the dashboard. Accuracy counts rated predictions only."""
    rated = [r for r in rows if r['correct'] is not None]
    lengths = [('under 100', 0, 100), ('100-299', 100, 300), ('300-599', 300, 600), ('600 or more', 600, 10**9)]
    bands = [('under 50%', 0, .5), ('50-79%', .5, .8), ('80-94%', .8, .95), ('95% or more', .95, 2)]

    def grouped(groups, key):
        result = []
        for label, low, high in groups:
            inside = [r for r in rows if low <= r[key] < high]
            judged = [r for r in inside if r['correct'] is not None]
            result.append(dict(label=label, count=len(inside), rated=len(judged),
                               correct=sum(r['correct'] for r in judged)))
        return result

    def level_accuracy(level):
        fixed = [r for r in rated if r['correct'] or r['gold']]
        judged = [(r['path'], r['path'] if r['correct'] else r['gold']) for r in fixed]
        judged = [(p, g) for p, g in judged if len(g) > level]
        return dict(level=level + 1, rated=len(judged), correct=sum(p[:level + 1] == g[:level + 1] for p, g in judged))

    confusion = Counter((' > '.join(r['names']), ' > '.join(r['gold_names'])) for r in rated if r['gold_names'])
    middle = sorted(r['milliseconds'] for r in rows)
    return dict(
        total=len(rows), rated=len(rated), correct=sum(r['correct'] for r in rated),
        median_milliseconds=middle[len(middle) // 2] if middle else None,
        mean_confidence=sum(r['confidence'] for r in rows) / len(rows) if rows else None,
        top_level=[dict(label=k, count=v) for k, v in Counter(r['names'][0] for r in rows).most_common(12)],
        paths=[dict(label=k, count=v) for k, v in Counter(' > '.join(r['names']) for r in rows).most_common(10)],
        sources=[dict(label=k, count=v) for k, v in Counter(r['source'] for r in rows).most_common()],
        days=[dict(label=k, count=v) for k, v in sorted(Counter(r['created'][:10] for r in rows).items())],
        length=grouped(lengths, 'words'), confidence=grouped(bands, 'confidence'),
        levels=[a for a in map(level_accuracy, range(4)) if a['rated']],
        confusion=[dict(predicted=a, corrected=b, count=n) for (a, b), n in confusion.most_common(10)])
