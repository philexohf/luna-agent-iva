"""Ordered fan-out for trusted, side-effect-free analysis functions only."""

from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
from threading import Event
from time import monotonic


# Shared across jobs. Never submit tool handlers or model-generated code here.
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="luna-analysis")


def analyze_snapshot(tasks, snapshot, cancelled, *, timeout=10):
    """Run up to eight (name, function) pairs with isolated inputs and a shared deadline.

    Each function receives (snapshot_copy, stopped). Running Python code must cooperate
    with stopped(). A late worker has no reference to the job or published results.
    """
    return analyze_forks([(name, fn, snapshot) for name, fn in tasks], cancelled, timeout=timeout)


def analyze_forks(tasks, cancelled, *, timeout=10):
    """Run trusted (name, function, projected input) triples under one deadline."""
    if not 1 <= len(tasks) <= 8 or not 0 < timeout <= 60:
        raise ValueError("Invalid analysis budget")
    deadline = monotonic() + timeout
    stop = Event()

    def stopped():
        return stop.is_set() or cancelled() or monotonic() >= deadline

    def run(fn, snapshot):
        if stopped():
            return ("cancelled" if cancelled() else "timeout", None)
        try:
            data = deepcopy(snapshot)
            if stopped():
                return ("cancelled" if cancelled() else "timeout", None)
            value = fn(data, stopped)
        except Exception:
            return "error", None
        if stopped():
            return ("cancelled" if cancelled() else "timeout", None)
        return "ok", value

    futures = [_POOL.submit(run, fn, data) for _, fn, data in tasks]
    pending = set(futures)
    try:
        while pending and not stopped():
            _, pending = wait(pending, timeout=max(0, min(.05, deadline - monotonic())))
        fallback = ("cancelled" if cancelled() else "timeout", None)
        return [(name, *(fallback if f in pending else f.result()))
                for (name, _, _), f in zip(tasks, futures)]
    finally:
        stop.set()
        for f in pending:
            f.cancel()
