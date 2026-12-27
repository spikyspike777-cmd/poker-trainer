"""Bounded local training history; no hand histories or screenshots are stored."""
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite

from .training_review import aggregate_unit
from .training_series import rated_actions


def fingerprint(r):
    # The source snapshot and evaluated choices identify a particular grading
    # problem. Frequency and display order do not affect the answer.
    data = [r.state.model_dump(mode='json', exclude_none=True) if r.state else None,
            aggregate_unit(r), sorted(rated_actions(r))]
    return sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False).encode()).hexdigest()


class Progress:
    KEY = 'attempts.v1'
    LIMIT = 1500

    def __init__(self, settings):
        self.s = settings

    def items(self):
        try:
            raw = json.loads(self.s.value(self.KEY, '[]'))
        except (ValueError, TypeError):
            return []
        if not isinstance(raw, list):
            return []
        rows = []
        for x in raw[-self.LIMIT:]:
            if not isinstance(x, dict) or not all(isinstance(x.get(k), str) for k in
                    ('time', 'key', 'source', 'fingerprint', 'unit', 'kind', 'status')):
                continue
            if len(x['fingerprint']) != 64 or x['status'] not in ('rated','unrated','skip'):
                continue
            loss = x.get('loss')
            if x['status'] == 'rated' and not (type(loss) in (float,int) and isfinite(loss) and loss >= 0):
                continue
            rows.append(x)
        return rows

    def add(self, a):
        r = a.decision
        rows = self.items()
        rows.append(dict(time=datetime.now(timezone.utc).isoformat(), key=r.key,
                         source=r.source, fingerprint=fingerprint(r), unit=aggregate_unit(r),
                         kind=a.kind, to=a.to, loss=a.loss,
                         status='skip' if a.kind=='skip' else 'unrated' if a.loss is None else 'rated'))
        self.s.setValue(self.KEY, json.dumps(rows[-self.LIMIT:], ensure_ascii=False))
        self.s.sync()

    def clear(self, sources=None):
        keep = [x for x in self.items() if x['source'] not in sources] if sources is not None else []
        if keep:
            self.s.setValue(self.KEY, json.dumps(keep, ensure_ascii=False))
        else:
            self.s.remove(self.KEY)
        self.s.sync()


def progress_stats(rows):
    tasks = defaultdict(list)
    for x in rows:
        tasks[x['key'],x['fingerprint'],x['unit']].append(x)
    pairs = defaultdict(list)
    for (_,_,unit), attempts in tasks.items():
        rated = [x['loss'] for x in attempts if x['status']=='rated']
        if len(rated)>=2 and unit in ('BB', 'турнирные BB'):
            pairs[unit].append((rated[0],rated[-1]))
    matched = {unit: (len(v), sum(x for x,y in v)/len(v), sum(y for x,y in v)/len(v))
               for unit,v in pairs.items()}
    return len(tasks), len(rows), matched
