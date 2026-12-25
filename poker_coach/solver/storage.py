"""Small opt-in cache of completed decisions. Never deserialize executable data."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import zlib
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from .. import session
from ..params import P
from .rust_cfr import solver_rs

# Bump for changes to strategies, tree construction or serialization.
VERSION = 13
LIMIT = 64 * 1024**2


def location():
    from PySide6.QtCore import QStandardPaths

    root = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.CacheLocation)
    if not root:
        raise OSError("Qt cache directory unavailable")
    return Path(root) / "poker-coach" / "decisions.db"


@lru_cache(maxsize=1)
def assets():
    root = Path(__file__).resolve().parents[1] / "data"
    digest = hashlib.sha256()
    for name in ("params.json","ranges_pb.json", "preflop_gto.json", "calibrator.joblib", "value_turn.npz", "river_policy.npz"):
        path = root / name
        if path.is_file():
            digest.update(name.encode()+b'\0'+path.read_bytes())
    return digest.hexdigest()


def key(state, backend, use_table):
    opts = (
        {
            k: v
            for k, v in vars(backend).items()
            if not k.startswith("_") and k not in ("calculation", "value_net")
        }
        if backend
        else {}
    )
    spec = (
        VERSION,
        assets(),
        getattr(solver_rs, "SOLVER_REVISION", 0),
        type(backend).__name__,
        opts,
        P,
        use_table,
        state.model_dump(mode="json"),
    )
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def connect():
    file = location()
    file.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(file, timeout=0.35)
    db.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, created INTEGER, data BLOB)")
    return db


def remember(state, backend, use_table, compute):
    from .. import requests
    requests.check()
    if getattr(backend,'value_net',None) is not None:
        result=compute();requests.check();return result
    try:
        ident = key(state, backend, use_table)
        with closing(connect()) as db:
            row = db.execute("SELECT data FROM cache WHERE key=?", (ident,)).fetchone()
        if row:
            data=zlib.decompressobj();raw=data.decompress(row[0],16*1024**2)
            if not data.eof or data.unused_data:raise ValueError('Некорректная запись кэша')
            def invalid(_):raise ValueError('Неконечное число в кэше')
            report=json.loads(raw,parse_constant=invalid)
            for k,to,f,ev in report['actions']:
                if k not in ('bet','raise','fold','check','call','allin') or not all(isinstance(z,(int,float)) for z in (to,f,ev)):raise ValueError('Повреждён ход в кэше')
            if state.contest:
                opponents = [p.name for p in state.contest.players[1:] if p.active]
                for view, name in zip(report["analysis"]["views"], opponents, strict=True):
                    view["name"] = name
            result = session.restore_analysis(report)
            result.all_actions = list(map(tuple, result.all_actions))
            result.mix = list(map(tuple, result.mix))
            result.hand_ev = {h: tuple(v) for h, v in result.hand_ev.items()}
            requests.check()
            result.source += " · из кэша"
            return result
    except (TypeError, ValueError, KeyError, AttributeError, IndexError, zlib.error):
        # Повреждённую запись замещает только новый завершённый расчёт.
        if 'ident' not in locals():
            result=compute();requests.check();return result
    except (OSError,sqlite3.Error):
        result=compute();requests.check();return result
    result = compute()
    requests.check()
    if not result.all_actions:
        return result
    try:
        saved = session.pack_analysis(result)
        if state.contest:
            for view in saved["views"]:
                view["name"] = ""
        data = zlib.compress(
            json.dumps(dict(analysis=saved, actions=result.all_actions), allow_nan=False).encode()
        )
        with requests.publish(),closing(connect()) as db, db:
            db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", (ident, time.time_ns(), data))
            db.execute(
                """DELETE FROM cache WHERE key IN
                 (SELECT key FROM (SELECT key, sum(length(data)) OVER (ORDER BY created DESC, key) AS total
                   FROM cache) WHERE total>?)""",
                (LIMIT,),
            )
    except (OSError, sqlite3.Error, ValueError, TypeError):
        pass
    return result
