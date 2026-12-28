"""Start the application on this computer."""
import argparse
import threading
from pathlib import Path

import uvicorn

from htc.app import llm
from htc.app.engine import Engine
from htc.app.server import Poller, create_app
from htc.app.store import Store

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=Path('results/hgclr'), help='Directory of finished HGCLR runs')
    parser.add_argument('--data', type=Path, default=Path('data/processed'))
    parser.add_argument('--database', type=Path, default=Path('results/app.sqlite'))
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--minutes', type=float, default=5, help='Time between provider checks, 0 to disable')
    parser.add_argument('--public', action='store_true',
                        help='Use this when the page is reachable from outside: needs APP_PASSWORD and hides private test documents')
    args = parser.parse_args()
    values = llm.settings()
    password, key = values.get('APP_PASSWORD'), values.get('OPENROUTER_API_KEY') or values.get('OPEN_ROUTER_API')
    if args.public and len(password or '') < 8:
        parser.error('--public needs APP_PASSWORD with at least 8 characters in .env')
    client = llm.Client(key, values.get('LLM_MODEL') or llm.MODEL, values.get('LLM_URL') or llm.URL) if key else None
    daily = int(values.get('LLM_DAILY_CALLS') or llm.DAILY_CALLS)
    args.database.parent.mkdir(parents=True, exist_ok=True)
    engine, store = Engine(args.runs, args.data, device=args.device), Store(args.database)
    poller = Poller(engine, store)

    def warm():  # the first prediction would otherwise wait for the model to load
        for dataset in ('wos_supervised', 'interpress'):
            name = poller.best_model(dataset)
            if name:
                engine.classify(name, 'warm up')
    threading.Thread(target=warm, daemon=True).start()
    if args.minutes:
        threading.Thread(target=poller.run, args=(args.minutes,), daemon=True).start()
    uvicorn.run(create_app(engine, store, poller, client, daily, password, args.public), host='127.0.0.1', port=args.port)
