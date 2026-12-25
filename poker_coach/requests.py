"""Каждый запрос владеет снимком входа и собственным (не глобальным) флагом отмены."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Event,RLock
from itertools import count
from hashlib import sha256
import json

_active=ContextVar("current_poker_request",default=None)
_ids=count(1)
class Cancelled(RuntimeError):pass
class Request:
    def __init__(self,state=None):
        self.id=next(_ids)
        self.snapshot=json.dumps(state.model_dump() if hasattr(state,"model_dump") else state,sort_keys=True,ensure_ascii=False,default=str)
        self.digest=sha256(self.snapshot.encode()).hexdigest();self._stop=Event();self._lock=RLock()
        try:
            from solver_rs import CancelFlag
            self.native=CancelFlag()
        except ImportError:self.native=None
    def cancel(self):
        with self._lock:
            self._stop.set()
            if self.native:self.native.cancel()
    @property
    def stopped(self):return self._stop.is_set()
    def check(self):
        if self.stopped:raise Cancelled("Расчёт отменён: входные данные изменились")
    @contextmanager
    def bind(self):
        key=_active.set(self)
        try:self.check();yield
        finally:_active.reset(key)
def current():return _active.get()
def check():
    if (r:=current()):r.check()
@contextmanager
def publish():
    r=current()
    if r:
        with r._lock:r.check();yield
    else:yield
def native_args():
    r=current();check()
    return {'cancel':r.native} if r and r.native is not None else {}
