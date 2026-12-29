"""Check the RCV1 tree of htc.adapters.news against the published hierarchy and list topic names."""
import json
import re
from pathlib import Path

from htc.adapters.news import code_path
from htc.datasets import require

LAST_TRAIN_ID = 26150  # LYRL2004 split of Lewis et al. (2004)


def hierarchy(text):
    """Read rcv1.topics.hier.orig into {code: (parent or None, description)}."""
    rows = re.findall(r'^parent:\s*(\S+)\s+child:\s*(\S+)\s+child-description:[ \t]*(.*?)\s*$', text, re.M)
    return {code: (None if parent == 'Root' else parent, name) for parent, code, name in rows if code != 'Root'}


def verify(topics):
    for code, (parent, _) in topics.items():
        path = code_path(code)
        require((path[-2] if len(path) > 1 else None) == parent, f'{code}: published parent is {parent}')


def split(uid):
    """Return the LYRL2004 partition of a Reuters item ID."""
    return 'train' if int(uid) <= LAST_TRAIN_ID else 'test'


if __name__ == '__main__':
    raw = Path('data/raw/rcv1')
    topics = hierarchy((raw/'rcv1.topics.hier.orig').read_text(encoding='latin-1'))
    require(len(topics) == 103, f'{len(topics)} topics')
    verify(topics)
    (raw/'topic_names.json').write_text(json.dumps({c: n for c, (_, n) in topics.items()}, indent=2) + '\n',
                                        encoding='utf-8')
    print(len(topics), 'topics, every parent matches the published hierarchy')
