"""Opt-in process-wide admission control for local OpenAI-compatible inference."""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from functools import lru_cache
from urllib.parse import urlsplit

import httpx
from openai import APITimeoutError, OpenAI

from .llm import LLMClient


class Admission:
    """Bound local requests across sessions. Prefer queued interactive turns."""

    def __init__(self, capacity):
        if not 1 <= capacity <= 16:
            raise ValueError("LUNA_EDGE_WORKERS must be 1..16")
        self.capacity = capacity
        self.active = 0
        self.condition = threading.Condition()
        self.queues = (deque(), deque())

    @contextmanager
    def slot(self, interactive, deadline, stop):
        token = object()
        queue = self.queues[0 if interactive else 1]
        with self.condition:
            if sum(map(len, self.queues)) >= 64:
                raise RuntimeError("local inference queue full")
            queue.append(token)
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if stop.is_set() or remaining <= 0:
                        raise TimeoutError("local request cancelled or expired")
                    first = (self.queues[0] or self.queues[1])[0]
                    if self.active < self.capacity and first is token:
                        self.active += 1
                        break
                    self.condition.wait(min(.1, remaining))
            finally:
                queue.remove(token)
                self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()


@lru_cache(maxsize=1)
def local_slots():
    return Admission(int(os.getenv("LUNA_EDGE_WORKERS", "2")))


class EdgeLLM(LLMClient):
    """Primary configuration remains editable. Local connection is always separate."""

    def __init__(self, config, *, mode, url, model, timeout=90, slots=None):
        super().__init__(config)
        parsed = urlsplit(url)
        if (mode not in ("local", "hybrid") or parsed.scheme != "http"
                or parsed.hostname not in ("127.0.0.1", "::1")
                or parsed.username is not None or parsed.password is not None
                or parsed.query or parsed.fragment or parsed.path.rstrip("/") != "/v1"
                or not parsed.port or not model.strip() or not 0 < timeout <= 600):
            raise ValueError("Invalid edge settings. Use http://127.0.0.1:PORT/v1 and a local model.")
        self.mode = mode
        self.timeout = timeout
        self.slots = slots or local_slots()
        self.local_model = model
        self.worker_reasoning = os.getenv("LUNA_EDGE_WORKER_REASONING", "").strip().lower()
        if self.worker_reasoning not in ("", "none"):
            raise ValueError("LUNA_EDGE_WORKER_REASONING must be empty or none")
        self.local_context = int(os.getenv("LUNA_EDGE_CONTEXT", "4096"))
        if self.local_context < 512:
            raise ValueError("LUNA_EDGE_CONTEXT must be at least 512")
        self.text_only = mode == "local" and os.getenv("LUNA_EDGE_TOOLS") != "1"
        self.local = OpenAI(base_url=url, api_key="local", timeout=timeout, max_retries=0,
                            http_client=httpx.Client(trust_env=False, follow_redirects=False))
        self._history = deque(maxlen=512)
        self._lock = threading.Lock()

    def metrics(self):
        with self._lock:
            return [dict(item) for item in self._history]

    def chat_stream(self, messages, tools=None, model=None, *, purpose="chat", local_only=False,
                    stop=None, deadline=None):
        start = time.monotonic()
        stop = stop or threading.Event()
        deadline = deadline or start + self.timeout
        if purpose not in ("chat", "summary", "worker"):
            raise ValueError("Unknown inference purpose")
        local = self.mode == "local" or local_only or purpose in ("summary", "worker")
        route = "edge" if local else self.config.resolve_route().id
        stat = dict(route=route, purpose=purpose, queue_ms=0, ttft_ms=None,
                    completion_tokens=None, status="error")
        usage = None
        try:
            if local:
                with self.slots.slot(purpose == "chat", deadline, stop):
                    stat["queue_ms"] = round((time.monotonic()-start)*1000, 2)
                    kwargs = dict(model=self.local_model, messages=messages, stream=True,
                                  temperature=0, max_tokens=512 if purpose == "worker" else 2048,
                                  timeout=max(.01, deadline-time.monotonic()))
                    if purpose == "worker" and self.worker_reasoning:
                        kwargs["reasoning_effort"] = self.worker_reasoning
                    if tools and self.text_only:
                        raise ValueError("Local text worker does not support tools")
                    if tools:
                        kwargs["tools"] = tools
                    stream = self.local.chat.completions.create(**kwargs)
                    try:
                        for chunk in stream:
                            if stop.is_set() or time.monotonic() >= deadline:
                                raise TimeoutError("local generation interrupted")
                            if chunk.usage:
                                usage = chunk.usage
                            if (purpose == "worker" and chunk.choices
                                    and getattr(chunk.choices[0], "finish_reason", None) == "length"):
                                stat["status"] = "truncated"
                            self._observe(stat, chunk, start)
                            yield chunk
                    finally:
                        stream.close()
            else:
                yield from self._primary(messages, tools, model, stat, start)
            if stat["status"] == "truncated":
                raise ValueError("Incomplete worker output")
            stat["status"] = "ok" if stat["ttft_ms"] is not None else "empty"
        except GeneratorExit:
            stat["status"] = "cancelled"
            raise
        except (TimeoutError, APITimeoutError, httpx.TimeoutException):
            stat["status"] = "cancelled" if stop.is_set() else "timeout"
            raise
        finally:
            stat["elapsed_ms"] = round((time.monotonic()-start)*1000, 2)
            with self._lock:
                self._history.append(stat)
            if local:
                self._report_usage(usage, "chat_stream" if purpose == "chat" else purpose,
                                   provider="edge", model=self.local_model,
                                   update_last=purpose == "chat")

    def _primary(self, messages, tools, model, stat, start):
        for chunk in super().chat_stream(messages, tools=tools, model=model):
            self._observe(stat, chunk, start)
            yield chunk

    @staticmethod
    def _observe(stat, chunk, start):
        if getattr(chunk, "usage", None):
            stat["completion_tokens"] = chunk.usage.completion_tokens
        if chunk.choices and stat["ttft_ms"] is None:
            delta = chunk.choices[0].delta
            if delta.content or getattr(delta, "tool_calls", None):
                stat["ttft_ms"] = round((time.monotonic()-start)*1000, 2)

    def summarize_local(self, messages):
        return self._text(messages, purpose="summary")

    def _text(self, messages, **options):
        return "".join(chunk.choices[0].delta.content or ""
                       for chunk in self.chat_stream(messages, **options) if chunk.choices).strip()

    def delegate(self, tasks, cancelled=lambda: False):
        """Isolated text-only workers. No tools, private chat history or write access."""
        if (not isinstance(tasks, list) or not 1 <= len(tasks) <= 8 or
                not all(isinstance(x, str) and 0 < len(x.strip()) <= 4096 for x in tasks)):
            raise ValueError("Expected 1..8 non-empty tasks of at most 4096 characters")
        deadline = time.monotonic() + self.timeout
        stop = threading.Event()

        def worker(task):
            messages = [{"role": "system", "content": "只完成给定子任务。简短回答，不假设能访问文件或工具。"},
                        {"role": "user", "content": task}]
            try:
                answer = self._text(messages, purpose="worker", deadline=deadline, stop=stop)
                return {"status": "ok" if answer else "empty", "text": answer}
            except (TimeoutError, APITimeoutError, httpx.TimeoutException):
                return {"status": "timeout"}
            except Exception:
                return {"status": "error"}

        if cancelled():
            return [{"status": "cancelled"} for _ in tasks]
        pool = ThreadPoolExecutor(max_workers=min(len(tasks), self.slots.capacity))
        try:
            futures = [pool.submit(worker, task) for task in tasks]
            pending = set(futures)
            failure = "timeout"
            while pending:
                if cancelled():
                    failure = "cancelled"
                    stop.set()
                    break
                if time.monotonic() >= deadline:
                    stop.set()
                    break
                _, pending = wait(pending, timeout=.05)
            return [{"status": failure} if f in pending else f.result() for f in futures]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)


def configured_client(config):
    mode = os.getenv("LUNA_EDGE_MODE", "off").strip().lower()
    if mode == "off":
        return LLMClient(config)
    return EdgeLLM(config, mode=mode, model=os.getenv("LUNA_EDGE_MODEL", "").strip(),
                   url=os.getenv("LUNA_EDGE_URL", "").strip(),
                   timeout=float(os.getenv("LUNA_EDGE_TIMEOUT", "90")))
