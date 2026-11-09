"""Local replay guard and streaming JSON; no tracking/model decisions here."""
import atexit
import fcntl
import json
import math
import os
from pathlib import Path
import resource
import tempfile
import numpy as np


def available_memory_bytes():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):return int(line.split()[1])*1024
    raise RuntimeError('Cannot determine available memory')


class ReplayBudget:
    def __init__(self, memory_limit_gib=3., reserve_memory_gib=2., lock_path=None):
        if memory_limit_gib<=0 or reserve_memory_gib<0:raise ValueError('Invalid memory budget')
        self.limit=int(memory_limit_gib*2**30);self.reserve=int(reserve_memory_gib*2**30)
        self.path=Path(lock_path or Path(tempfile.gettempdir())/f'super_saha_tracking_replay_{os.getuid()}.lock')
        self.handle=None;self.previous=None

    def acquire(self):
        self.handle=self.path.open('a+')
        try:fcntl.flock(self.handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            self.handle.close();self.handle=None
            raise RuntimeError('Another local tracking replay is running; run experiments sequentially') from None
        try:
            limit=min(self.limit,available_memory_bytes()-self.reserve)
            if limit<2**30:raise RuntimeError('Not enough free memory after reserving system RAM')
            current=int(Path('/proc/self/statm').read_text().split()[0])*os.sysconf('SC_PAGE_SIZE')
            if limit<current+256*2**20:raise RuntimeError('Memory budget is too small for loaded libraries; close applications first')
            self.previous=resource.getrlimit(resource.RLIMIT_AS)
            hard=self.previous[1]
            if hard!=resource.RLIM_INFINITY:limit=min(limit,hard)
            soft=self.previous[0]
            if soft!=resource.RLIM_INFINITY:limit=min(limit,soft)
            resource.setrlimit(resource.RLIMIT_AS,(limit,hard))
            self.effective_limit=limit
            atexit.register(self.close)
            return self
        except BaseException:
            self.close();raise

    def close(self):
        if self.previous is not None:
            resource.setrlimit(resource.RLIMIT_AS,self.previous);self.previous=None
        if self.handle is not None:
            fcntl.flock(self.handle,fcntl.LOCK_UN);self.handle.close();self.handle=None

    def __enter__(self):return self.acquire()
    def __exit__(self,*args):self.close()


def _json_chunks(value):
    if isinstance(value,np.ndarray):
        if value.ndim==0:yield from _json_chunks(value.item());return
        value=iter(value)
        yield '['
        first=True
        for child in value:
            if not first:yield ','
            first=False;yield from _json_chunks(child)
        yield ']';return
    if isinstance(value,np.generic):value=value.item()
    if isinstance(value,dict):
        yield '{'
        for i,(key,child) in enumerate(value.items()):
            if i:yield ','
            yield json.dumps(str(key));yield ':';yield from _json_chunks(child)
        yield '}';return
    if isinstance(value,(list,tuple)):
        yield '['
        for i,child in enumerate(value):
            if i:yield ','
            yield from _json_chunks(child)
        yield ']';return
    if isinstance(value,float) and not math.isfinite(value):value=None
    yield json.dumps(value,allow_nan=False)


def write_json(path,value):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    try:
        with temporary.open('w') as handle:handle.writelines(_json_chunks(value))
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True);raise


def write_jsonl(path,rows):
    path=Path(path);temporary=path.with_name(path.name+'.partial')
    try:
        with temporary.open('w') as handle:
            for row in rows:
                handle.writelines(_json_chunks(row));handle.write('\n')
        temporary.replace(path)
    except BaseException:
        temporary.unlink(missing_ok=True);raise
