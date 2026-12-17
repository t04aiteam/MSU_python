# Doc afis.config o thu muc goc repo; duong dan tuong doi tinh tu thu muc goc (repo chay duoc o bat ky dau).
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load():
    with open(os.path.join(ROOT, 'afis.config')) as f:
        c = json.load(f)
    return {k: (os.path.join(ROOT, v) if isinstance(v, str) and v not in ('', 'None') and not os.path.isabs(v) else v)
            for k, v in c.items()}
