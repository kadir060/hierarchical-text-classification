"""HTTP API and page. Run python -m htc.app --help."""
import base64
import csv
import hmac
import io
import json
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from htc.app import llm
from htc.app.engine import read_taxonomy, summarize
from htc.app.news import PROVIDERS, Client, fresh
from htc.app.store import analytics

STATIC = Path(__file__).parent/'static'
LLM_CHARACTERS = 40_000
HIEPS = 'hieps-'


class Text(BaseModel):
    text: str = Field(min_length=20, max_length=200_000)
    model: str
    save_text: bool = False
    policy: str = "AP tuned"
    title: str | None = Field(None, max_length=500)


class Document(BaseModel):
    text: str = Field(min_length=20, max_length=LLM_CHARACTERS)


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


def protect(app, password):
    """Ask for the password on every request. Any user name is accepted."""
    failures = {}  # visitor: times of wrong passwords in the last minute

    @app.middleware('http')
    async def check(request: Request, proceed):
        kind, _, value = request.headers.get('authorization', '').partition(' ')
        now = time.monotonic()
        visitor = request.headers.get('cf-connecting-ip') or (request.client.host if request.client else '')
        recent = [t for t in failures.pop(visitor, []) if now - t < 60]
        if recent:
            failures[visitor] = recent
        if value and len(recent) >= 20:
            return PlainTextResponse('Too many wrong passwords. Wait a minute.', 429)
        try:
            given = base64.b64decode(value).partition(b':')[2] if kind.lower() == 'basic' else b''
        except ValueError:
            given = b''
        if not hmac.compare_digest(given, password.encode()):
            if value:
                failures[visitor] = [*recent, now]
            return PlainTextResponse('Password required', 401, {'WWW-Authenticate': 'Basic realm="Strata", charset="UTF-8"'})
        return await proceed(request)


def create_app(engine, store, poller, client=None, daily=llm.DAILY_CALLS, password=None, public=False):
    """client is an llm.Client. public hides the private test documents and the API documentation."""
    if public and not password:
        raise ValueError('A public site needs a password')
    app = FastAPI(title='Hierarchical text classification', **(dict(docs_url=None, redoc_url=None, openapi_url=None)
                                                               if public else {}))
    if password:
        protect(app, password)
    if client:
        client.allow = lambda: store.take_call(daily)

    from fastapi.staticfiles import StaticFiles
    from htc.app.research import research
    app.include_router(research(engine.data, public, allow_cuda=False))
    app.mount('/static', StaticFiles(directory=STATIC), name='static')

    def hosted_datasets():
        from experiments.prompt.compare import NAMES
        allowed = set(NAMES) | {r['dataset'] for r in engine.available().values()}
        return sorted(n for n in allowed if (engine.data/n/'taxonomy.json').is_file())

    def dataset_of(model):
        if model.startswith(HIEPS) and model[len(HIEPS):] in hosted_datasets():
            return model[len(HIEPS):]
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

    app.state.last_request = 'No requests yet'

    @app.get('/api/status')
    def status():
        from htc.app.research import ARCHIVE, BOOK
        counts = {}
        for name in hosted_datasets():
            try:
                counts[name] = len(read_taxonomy(engine.data/name/'taxonomy.json').nodes)
            except Exception:
                counts[name] = None
        try:
            used = store.calls_today()
        except Exception:
            used = None
        return dict(sqlite=used is not None, used=used, limit=daily, public=public,
                    configured=bool(client), model=client.model if client else None,
                    last_request=app.state.last_request, taxonomies=counts,
                    hgclr=list(engine.available()), archive=not public and ARCHIVE.is_file() and BOOK.is_file())

    @app.post('/api/history/clear')
    def clear(item: dict):
        if public or item.get('confirm') != 'clear-manual':
            raise HTTPException(403, 'Private mode and confirmation required')
        return dict(deleted=store.clear_manual())

    @app.get('/api/models')
    def models():
        return dict(models=list(engine.available().values()), hosted_datasets=hosted_datasets() if client else [],
                    providers=[dict(key=p.key, name=p.name, dataset=p.dataset, **poller.status[p.key])
                               for p in PROVIDERS.values()],
                    llm=dict(name=client.model, used=store.calls_today(), limit=daily) if client else None)

    @app.get('/api/taxonomy/{model}')
    def taxonomy(model: str):
        tree = read_taxonomy(engine.data/dataset_of(model)/'taxonomy.json')
        return [dict(id=k, name=n.name, parent=n.parents[0] if n.parents else None) for k, n in tree.nodes.items()]

    @app.post('/api/classify')
    def classify(item: Text):
        if item.model.startswith(HIEPS):
            raise HTTPException(404, "Unknown HGCLR model")
        dataset = dataset_of(item.model)
        text = item.text.strip()
        result = engine.classify(item.model, text)
        return dict(result, id=store.add(result, dataset, text, title=item.title, save_text=item.save_text and not public), summary=summarize(text))

    def ask(work):
        if not client:
            raise HTTPException(503, 'No language model is set up. Add an API key to .env.')
        try:
            result = work()
            app.state.last_request = 'Successful'
            return result
        except llm.LLMError as error:
            app.state.last_request = 'Failed'
            raise HTTPException(503, str(error)) from error

    @app.post('/api/hieps')
    def hieps(item: Text):
        dataset = dataset_of(item.model)
        text = item.text.strip()
        if len(text) > LLM_CHARACTERS:
            raise HTTPException(422, f'HiEPS reads at most {LLM_CHARACTERS:,} characters')
        tree = read_taxonomy(engine.data/dataset/'taxonomy.json')
        from htc.app.live import POLICIES
        if item.policy not in POLICIES:
            raise HTTPException(422, 'Unknown HiEPS policy')
        result = ask(lambda: llm.classify(client, dataset, tree, text, policy=item.policy))
        # Without an answer there is no category to rate or count.
        return dict(result, id=store.add(result, dataset, text, title=item.title, save_text=item.save_text and not public) if result['path'] else None)

    @app.post('/api/insights')
    def insights(item: Document):
        return ask(lambda: llm.insights(client, item.text.strip()))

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
        writer.writerow('id created source url title words dataset model predicted confidence correct corrected note policy llm'.split())
        def safe(value):  # spreadsheet programs run cells that start with these characters
            return "'" + value if isinstance(value, str) and value[:1] in '=+-@\t\r' and value else value
        for r in select(source, model, days):
            writer.writerow(map(safe, (r['id'], r['created'], r['source'], r['url'], None if public else r['title'], r['words'], r['dataset'],
                            r['model'], ' > '.join(r['names']), r['confidence'], r['correct'],
                            ' > '.join(r['gold_names'] or []), None if public else r['note'], r['policy'], r['llm'])))
        return PlainTextResponse('\ufeff' + out.getvalue(), media_type='text/csv; charset=utf-8',
                                 headers={'Content-Disposition': 'attachment; filename="predictions.csv"'})

    return app
