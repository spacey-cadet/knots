import asyncio
import json

import pytest

from knots import catalogs, engine, extraction, fastindex
from knots.catalogs import ContentItem
from knots.extraction import Interest


@pytest.fixture
def fast(tmp_path, monkeypatch):
    interest = Interest(topic="free will", depth="deep", sentiment="curious", mentions=1,
                        concepts=["determinism"], keywords=["free will"],
                        implicit_themes=["someone else's theme"])
    items = [ContentItem(title=t, content_type=k, source_url=f"https://example.org/{k}", topic="free will",
                         topic_overlap_score=0.9, abstract="A story about free will and determinism.",
                         matched_keywords=["free will"], rating=7.8, popularity=900, year="2015")
             for t, k in (("A Film", "movie"), ("A Video", "video"))]
    p = tmp_path / "index.json"
    p.write_text(json.dumps({"topics": [{"name": "free will", "interest": interest.to_dict(),
                                         "items": [i.to_dict() for i in items]}]}))
    monkeypatch.setenv("KNOTS_INDEX", str(p))

    async def boom(*a, **k):
        raise AssertionError("fast mode must not call a model or a catalog")
    monkeypatch.setattr(engine, "search_content", boom)
    monkeypatch.setattr(extraction, "extract", boom)
    monkeypatch.setattr(catalogs, "search_content", boom)


def test_answers_from_index_without_leaking_themes(fast):
    plan = asyncio.run(engine.plan(["Do we really have free will?"]))
    assert plan["extractor"] == "index"
    assert plan["response"]["picks"]
    assert "someone else's theme" not in json.dumps(plan)


def test_unknown_subject_gets_nothing(fast):
    plan = asyncio.run(engine.plan(["sourdough starters"]))
    assert plan["response"]["picks"] == []


def test_videos_can_be_left_out(fast):
    _, items = fastindex.lookup("free will", include_videos=False)
    assert [i.content_type for i in items] == ["movie"]


def test_missing_index_is_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("KNOTS_INDEX", str(tmp_path / "none.json"))
    assert fastindex.lookup("free will") == ([], [])


def test_on_by_default_only_with_an_index(fast, monkeypatch, tmp_path):
    assert fastindex.enabled()
    monkeypatch.setenv("KNOTS_FAST", "0")
    assert not fastindex.enabled()
    monkeypatch.delenv("KNOTS_FAST")
    monkeypatch.setenv("KNOTS_INDEX", str(tmp_path / "none.json"))
    assert not fastindex.enabled()
