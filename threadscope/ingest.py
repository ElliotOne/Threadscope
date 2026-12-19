import json
import re
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


NAME = re.compile(r"conversations(?:[-_]\d+)?\.json")

# ChatGPT stores citations, cards and links as private-use characters around a
# kind and its fields: U+E200 kind U+E202 field U+E202 field U+E201.
MARKUP = re.compile("\ue200([^\ue200-\ue202]*)(?:\ue202([^\ue201]*))?(?:\ue201|$)")


def records(source):
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if NAME.fullmatch(f.name))
        if not files:
            raise ValueError(f"No conversations JSON in {p}")
        for file in files:
            with file.open("rb") as f:
                yield from unpack(json.load(f))
    elif zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            names = [
                n
                for n in z.namelist()
                if NAME.fullmatch(Path(n).name)
            ]
            if not names:
                raise ValueError("No conversations JSON in ZIP")
            for name in sorted(names):
                with z.open(name) as f:
                    yield from unpack(json.load(f))
    else:
        with p.open("rb") as f:
            yield from unpack(json.load(f))


def unpack(data):
    if isinstance(data, dict):
        data = data.get("conversations", [data])
    if not isinstance(data, list):
        raise ValueError("Expected a conversation list")
    yield from data


def readable(match):
    """Keep the words the ChatGPT app would show. Drop citations and widgets."""
    kind, body = match[1], match[2] or ""
    fields = body.split("\ue202")
    if kind == "url":
        return " ".join(f for f in fields if f)
    if kind == "message_reaction":
        return fields[0]
    if kind in ("entity", "writing"):
        try:
            data = json.loads(body, strict=False)
        except ValueError:
            return ""
        # An entity is [type, name, description].
        if kind == "entity" and isinstance(data, list) and len(data) > 1:
            return str(data[1])
        if kind == "writing" and isinstance(data, dict):
            return max((v for v in data.values() if isinstance(v, str)), key=len, default="")
    return ""


def clean(text):
    return re.sub("[\ue200-\ue206]", "", MARKUP.sub(readable, text))


def branch(c):
    nodes = c.get("mapping") or {}
    key = c.get("current_node")
    if key is None:
        leaves = nodes.keys() - {v.get("parent") for v in nodes.values()}
        if len(leaves) != 1:
            return []
        key = leaves.pop()
    seen = set()
    path = []
    while key is not None:
        if key in seen or key not in nodes:
            return []
        seen.add(key)
        node = nodes[key]
        m = node.get("message") or {}
        key = node.get("parent")
        role = (m.get("author") or {}).get("role")
        if role not in ("assistant", "user") or (m.get("metadata") or {}).get(
            "is_visually_hidden_from_conversation"
        ):
            continue
        text = clean(
            " ".join(
                t
                for t in (m.get("content") or {}).get("parts", [])
                if isinstance(t, str)
            )
        ).strip()
        if not text:
            continue
        try:
            day = (
                datetime.fromtimestamp(float(m.get("create_time")), timezone.utc)
                .date()
                .isoformat()
            )
        except (ValueError, TypeError, OverflowError, OSError):
            day = "unknown"
        path.append(dict(role=role, text=text, day=day))
    return path[::-1]


def load(source, include_long=False):
    threads = []
    rows = []
    stats = Counter()
    seen = set()
    for c in records(source):
        stats["input"] += 1
        uid = c.get("conversation_id") or c.get("id")
        if uid and uid in seen:
            stats["duplicate"] += 1
            continue
        path = branch(c)
        if not path:
            stats["empty_or_invalid"] += 1
            continue
        if uid:
            seen.add(uid)
        tid = len(threads)
        threads.append(dict(title=c.get("title") or "Untitled", messages=path))
        turn = 0
        for pos, m in enumerate(path):
            if m["role"] != "user":
                continue
            turn += 1
            text = m["text"]
            if not include_long and (
                len(text) > 1200 or re.search(r"^>|\x60\x60\x60|^From: ", text, re.M)
            ):
                stats["excluded"] += 1
                continue
            rows.append(dict(thread=tid, pos=pos, turn=turn, day=m["day"], text=text))
    if not rows:
        raise ValueError(
            "No eligible user messages. Check export format or try --include-long."
        )
    return threads, rows, dict(stats)
