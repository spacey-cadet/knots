"""
Fast mode (KNOTS_FAST=1): answer from a prebuilt local index so a request makes no model or catalog calls.

scripts/build_index.py runs the normal (slow) retrieval ahead of time for a list of topics and writes
KNOTS_INDEX (default data/knots_index.json). At request time the person's words are matched to those topics
by shared words. No shared word means no match: Knots says nothing rather than guessing.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import fields

from .catalogs import ContentItem
from .extraction import STOPWORDS, Interest

MAX_TOPICS = 3
_loaded: tuple[tuple[str, float], list] | None = None      # ((path, mtime), rows)


def enabled() -> bool:
    return os.environ.get("KNOTS_FAST") == "1"


def path() -> str:
    return os.environ.get("KNOTS_INDEX", "data/knots_index.json")


def _words(text: str) -> set[str]:
    # crude plural folding, so "black holes" finds "black hole"
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w
            for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def _make(cls, data: dict):
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in known})


def load() -> list:
    """[(Interest, [ContentItem], phrases)], reread only when the file changes. Missing or bad file: []."""
    global _loaded
    try:
        stamp = (path(), os.path.getmtime(path()))
        if _loaded and _loaded[0] == stamp:
            return _loaded[1]
        with open(path(), encoding="utf-8") as f:
            rows = []
            for r in json.load(f)["topics"]:
                it = _make(Interest, r["interest"])
                phrases = [w for p in (it.topic, *it.concepts, *it.keywords) if (w := _words(p))]
                rows.append((it, [_make(ContentItem, x) for x in r["items"]], phrases))
    except (OSError, ValueError, KeyError, TypeError):
        return []
    _loaded = (stamp, rows)
    return rows


def lookup(text: str, include_videos: bool = True) -> tuple[list[Interest], list[ContentItem]]:
    """The indexed topics the text mentions, best first, with their stored candidates.
    A topic matches only if EVERY word of its topic, a concept or a keyword is in the text."""
    said = _words(text)
    scored = []
    for n, (it, items, phrases) in enumerate(load()):
        score = sum(len(p) for p in phrases if p <= said)
        if score:
            scored.append((-score, n, it, items))
    interests, found = [], []
    for _, _, it, items in sorted(scored, key=lambda s: s[:2])[:MAX_TOPICS]:
        # themes belong to whoever's text built the index, never to this person
        interests.append(_make(Interest, {**it.to_dict(), "implicit_themes": [], "theme_evidence": {},
                                          "theme_rank": {}, "theme_confidence": {}, "rationale": "",
                                          "counterpoint": "", "counter_keywords": []}))
        found += [_make(ContentItem, {**x.to_dict(), "topic": it.topic, "challenge": ""})
                  for x in items if include_videos or x.content_type != "video"]
    return interests, found
