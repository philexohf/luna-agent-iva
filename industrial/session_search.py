"""Disposable, project-scoped full-text index of saved conversations."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from .util import read_json


_REFERENCE = re.compile(
    r"(?<![a-zA-Z0-9_])(?P<id>run_[0-9a-f]{12}|exp_[0-9a-f]{64}|sol_[0-9a-f]{12})"
    r"(?![a-zA-Z0-9_])(?:[ \t]{0,4}@?[ \t]{0,4}(?:[vV]|版本)[ \t]{0,4}(?P<version>[1-9][0-9]{0,8})(?![a-zA-Z0-9_]))?"
)

_CREDENTIAL = re.compile(
    r"""(?i)(?:\b(?:sk|tvly|ghp|github_pat)[_-][a-z0-9_-]{8,}|\bbearer\s+\S+"""
    r"""|(?:api[_ -]?key|password|token|secret|密钥|密码)["']?\s*[:=：]\s*[^\r\n]+"""
    r"""|data:[^\s,]+;base64,\S+)"""
)


def is_identifier(query: str) -> bool:
    """Standalone device codes, error codes and generated record identifiers."""
    return bool(re.fullmatch(r"(?=[A-Za-z0-9_-]*[0-9])[A-Za-z][A-Za-z0-9_-]*", query)
                or _REFERENCE.fullmatch(query))


def _clean(text):
    return _CREDENTIAL.sub("[已隐藏]", text).replace("\x00", " ").strip()


def _messages(data):
    yield 0, "title", _clean(str(data.get("name") or data["id"]))
    for number, msg in enumerate(data["messages"], 1):
        if not isinstance(msg, dict) or msg.get("role") not in ("user", "assistant"):
            continue
        content = msg.get("content")
        parts = content if isinstance(content, list) else [content]
        lines = []
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "text":
                part = part.get("text")
            if isinstance(part, str):
                lines.append(part)
        calls = msg.get("tool_calls")
        if msg["role"] == "assistant" and isinstance(calls, list):
            for call in calls:
                fn = call.get("function") if isinstance(call, dict) else None
                name = fn.get("name") if isinstance(fn, dict) else None
                if isinstance(name, str) and re.fullmatch(r"[\w.-]{1,128}", name):
                    lines.append(f"[工具] {name}")
        visible = "\n".join(lines)
        if msg["role"] == "user":
            # The chat endpoint appends extracted attachment text to the prompt.
            visible = re.split(r"(?m)^\[(?:图片)?附件 [^\]\n]+\]", visible, maxsplit=1)[0]
        text = _clean(visible)
        if text:
            yield number, msg["role"], text


class SessionIndex:
    """Only used under the owning SessionStore lock."""

    def __init__(self, scope, *, fts=True):
        self.scope = scope
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.execute("CREATE TABLE files(sid TEXT PRIMARY KEY, stamp TEXT, title TEXT, updated TEXT)")
        self.fts = False
        if fts:
            try:
                self.db.execute("CREATE VIRTUAL TABLE docs USING fts5(sid UNINDEXED, n UNINDEXED,"
                                " role UNINDEXED, body, tokenize='trigram')")
                self.fts = True
            except sqlite3.OperationalError:
                pass
        if not self.fts:
            self.db.execute("CREATE TABLE docs(sid TEXT, n INTEGER, role TEXT, body TEXT)")

    def drop(self, sid):
        with self.db:
            self.db.execute("DELETE FROM docs WHERE sid=?", (sid,))
            self.db.execute("DELETE FROM files WHERE sid=?", (sid,))

    def sync(self, folder: Path):
        pid, uid = self.scope
        old = dict(self.db.execute("SELECT sid,stamp FROM files"))
        for path in folder.glob("ses_*.json"):
            if path.is_symlink() or not path.is_file():
                continue
            sid = path.stem
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            stamp = f"{stat.st_mtime_ns}:{stat.st_size}:{stat.st_ino}"
            if old.pop(sid, None) == stamp:
                continue
            self.drop(sid)
            try:
                data = read_json(path)
            except (UnicodeError, RecursionError):
                continue
            if (not isinstance(data, dict) or data.get("id") != sid or data.get("owner") != uid
                    or data.get("project_id") != pid or not isinstance(data.get("messages"), list)):
                continue
            title = _clean(str(data.get("name") or sid))[:120]
            with self.db:
                self.db.execute("INSERT INTO files VALUES(?,?,?,?)",
                                (sid, stamp, title, str(data.get("updated_at", ""))[:32]))
                self.db.executemany("INSERT INTO docs VALUES(?,?,?,?)",
                                    ((sid, n, role, body) for n, role, body in _messages(data)))
        for sid in old:
            self.drop(sid)

    def search(self, query, limit):
        query = query.strip() if isinstance(query, str) else ""
        if not 1 <= len(query) <= 128 or "\x00" in query:
            raise ValueError("请输入 1–128 个字符的关键词")
        if type(limit) is not int or not 1 <= limit <= 50:
            raise ValueError("limit 须为 1–50 的整数")
        # Literal phrase only. FTS5 trigrams cannot match one or two characters.
        where, args = "", []
        if self.fts and len(query) >= 3:
            where = "docs MATCH ? AND "
            args.append('"' + query.replace('"', '""') + '"')
        identifier = None
        if is_identifier(query):
            identifier = re.compile(r"(?<![a-z0-9_-])" + re.escape(query) + r"(?![a-z0-9_-])", re.ASCII | re.I)
        rows = self.db.execute(
            "SELECT sid,title,updated,n,role,body,instr(lower(body),lower(?)) AS pos "
            "FROM docs JOIN files USING(sid) WHERE " + where +
            "pos > 0 ORDER BY updated DESC, sid, n LIMIT ?", (query, *args, -1 if identifier else limit))
        hits = []
        for sid, title, updated, n, role, body, pos in rows:
            if identifier:
                # A longer code can precede the real hit, including in the same message.
                match = identifier.search(body)
                if not match:
                    continue
                pos = match.start() + 1
            start = max(0, pos - 1 - 65)
            end = pos - 1 + len(query)
            hits.append(dict(session_id=sid, name=title, updated_at=updated, number=n, role=role,
                             before=body[start:pos-1], match=body[pos-1:end], after=body[end:end+100],
                             offset=start))
            if len(hits) == limit:
                break
        return hits

    def read(self, sid, number, offset):
        if (not isinstance(sid, str) or type(number) is not int or number < 0
                or type(offset) is not int or offset < 0):
            raise ValueError("请提供会话编号、消息序号和非负偏移量")
        row = self.db.execute("SELECT role,body FROM docs WHERE sid=? AND n=?", (sid, number)).fetchone()
        if not row:
            raise KeyError("找不到已保存的消息")
        role, body = row
        if offset > len(body):
            raise ValueError("偏移量超出消息长度")
        end = offset + 2000
        # Check identifier boundaries in the full message, never a truncated ID.
        refs = {}
        for match in _REFERENCE.finditer(body, offset, min(len(body), end + 128)):
            if match.start() >= end:
                break
            if match.end() > end:
                end = match.start()
                break
            ref = match["id"]
            version = int(match["version"]) if ref.startswith("sol_") and match["version"] else None
            refs[ref, version] = None
        return dict(session_id=sid, number=number, role=role, text=body[offset:end], mentions=list(refs),
                    next_offset=end if end < len(body) else None)
