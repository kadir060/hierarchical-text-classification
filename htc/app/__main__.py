"""Start the application on this computer."""
import argparse
import threading
from pathlib import Path

import uvicorn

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
    args = parser.parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    engine, store = Engine(args.runs, args.data, device=args.device), Store(args.database)
    poller = Poller(engine, store)
    if args.minutes:
        threading.Thread(target=poller.run, args=(args.minutes,), daemon=True).start()
    uvicorn.run(create_app(engine, store, poller), host='127.0.0.1', port=args.port)
