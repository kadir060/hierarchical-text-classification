"""HTTP API and page. Run python -m htc.app --help."""
import csv
import io
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from htc.app.engine import read_taxonomy, summarize
from htc.app.news import PROVIDERS, Client, fresh
from htc.app.store import analytics

STATIC = Path(__file__).parent/'static'


class Text(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    model: str
    title: str | None = Field(None, max_length=500)


class Rating(BaseModel):
    prediction: int
    correct: bool
    path: list[int] | None = None
    note: str | None = Field(None, max_length=2000)


class Poller:
    """Classifies new provider documents in the background."""

    def __init__(self, engine, store, client=None, limit=5):
        self.engine, self.store, self.client, self.limit = engine, store, client or Client(), limit
        self.status = {key: dict(checked=None, error=None) for key in PROVIDERS}
        self.busy, self.stop = threading.Lock(), threading.Event()

    def best_model(self, dataset):
        """Use the finished run with the highest test Micro-F1 for a dataset."""
        runs = [r for r in self.engine.available().values() if r['dataset'] == dataset]
        return max(runs, key=lambda r: r['micro_f1'])['name'] if runs else None

    def poll(self):
        if not self.busy.acquire(blocking=False):
            return 0
        added = 0
        try:
            for key, provider in PROVIDERS.items():
                model, error = self.best_model(provider.dataset), None
                if not model:
                    self.status[key] = dict(checked=None, error='No trained model for this provider yet')
                    continue
                try:
                    for item in fresh(provider, self.client, lambda u: self.store.known(u, model), self.limit):
                        text = f"{item['title']}\n{item['text']}"
                        result = self.engine.classify(model, text)
                        added += bool(self.store.add(result, provider.dataset, text, key, item['url'], item['title']))
                except Exception as problem:  # one provider must not stop the others
                    error = f'{type(problem).__name__}: {problem}'[:200]
                self.status[key] = dict(checked=datetime.now(timezone.utc).isoformat(timespec='seconds'), error=error)
        finally:
            self.busy.release()
        return added

    def run(self, minutes):
        while not self.stop.is_set():
            self.poll()
            self.stop.wait(60 * minutes)


def create_app(engine, store, poller):
    app = FastAPI(title='Hierarchical text classification')

    from fastapi.staticfiles import StaticFiles
    from htc.app.research import research
    app.include_router(research(engine.data))
    app.mount('/static', StaticFiles(directory=STATIC), name='static')

    def dataset_of(model):
        found = engine.available().get(model)
        if not found:
            raise HTTPException(404, 'Unknown model')
        return found['dataset']

    def select(source, model, days):
        since = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat() if days else None
        return store.rows(source or None, model or None, since)

    @app.get('/')
    def page():
        return FileResponse(STATIC/'index.html')

    @app.get('/api/models')
    def models():
        return dict(models=list(engine.available().values()),
                    providers=[dict(key=p.key, name=p.name, dataset=p.dataset, **poller.status[p.key])
                               for p in PROVIDERS.values()])

    @app.get('/api/taxonomy/{model}')
    def taxonomy(model: str):
        tree = read_taxonomy(engine.data/dataset_of(model)/'taxonomy.json')
        return [dict(id=k, name=n.name, parent=n.parents[0] if n.parents else None) for k, n in tree.nodes.items()]

    @app.post('/api/classify')
    def classify(item: Text):
        dataset = dataset_of(item.model)
        text = item.text.strip()
        result = engine.classify(item.model, text)
        return dict(result, id=store.add(result, dataset, text, title=item.title), summary=summarize(text))

    @app.post('/api/feedback')
    def feedback(item: Rating):
        row = store.get(item.prediction)
        if not row:
            raise HTTPException(404, 'Unknown prediction')
        names = None
        if not item.correct and item.path:
            tree = read_taxonomy(engine.data/row['dataset']/'taxonomy.json')
            if not tree.is_valid_path(item.path):
                raise HTTPException(422, 'The corrected path is not in the taxonomy')
            if item.path == json.loads(row['path']):
                raise HTTPException(422, 'The corrected path equals the prediction')
            names = [tree.nodes[i].name for i in item.path]
        store.rate(item.prediction, item.correct, None if item.correct else item.path, names, item.note)
        return dict(saved=True)

    @app.get('/api/news')
    def news(limit: int = 60):
        rows = store.rows('news', limit=max(1, min(limit, 200)))
        keys = ('id', 'created', 'source', 'url', 'title', 'excerpt', 'words', 'model', 'names', 'confidence',
                'correct', 'gold_names')
        return [{k: r[k] for k in keys} for r in rows]

    @app.post('/api/news/refresh')
    def refresh():
        return dict(added=poller.poll())

    @app.get('/api/analytics')
    def report(source: str = '', model: str = '', days: int = 0):
        return analytics(select(source, model, days))

    @app.get('/api/export.csv')
    def export(source: str = '', model: str = '', days: int = 0):
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow('id created source url title words dataset model predicted confidence correct corrected note'.split())
        def safe(value):  # spreadsheet programs run cells that start with these characters
            return "'" + value if isinstance(value, str) and value[:1] in '=+-@\t\r' and value else value
        for r in select(source, model, days):
            writer.writerow(map(safe, (r['id'], r['created'], r['source'], r['url'], r['title'], r['words'], r['dataset'],
                            r['model'], ' > '.join(r['names']), r['confidence'], r['correct'],
                            ' > '.join(r['gold_names'] or []), r['note'])))
        return PlainTextResponse('\ufeff' + out.getvalue(), media_type='text/csv; charset=utf-8',
                                 headers={'Content-Disposition': 'attachment; filename="predictions.csv"'})

    return app
