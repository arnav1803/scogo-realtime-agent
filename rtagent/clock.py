"""Wall clock with sub-millisecond resolution, comparable with Date.now() in a page.

time.time() on Windows can tick every ~15 ms, which is too coarse for this project.
"""
import time


def _offset():
    start = time.time()
    while (tick := time.time()) == start:
        pass
    return tick - time.perf_counter()


_OFFSET = _offset()


def now() -> float:
    return _OFFSET + time.perf_counter()
