import pytest
from starlette.testclient import TestClient

import server


def _tools(app):
    import asyncio
    return {t.name for t in asyncio.run(app.list_tools())}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("KNOTS_ALL_TOOLS", "KNOTS_EXPLORER", "KNOTS_OPERATOR_NAME", "KNOTS_CONTACT_EMAIL", "KNOTS_COUNTRY"):
        monkeypatch.delenv(k, raising=False)


def test_addon_sees_only_the_four_tools():
    assert {f.__name__ for f in server.exposed_tools()} == {"knots_partner", "rate_pick", "what_do_you_remember", "forget_me"}
    assert _tools(server.create_mcp()) == {"knots_partner", "rate_pick", "what_do_you_remember", "forget_me"}


def test_explorer_or_flag_exposes_everything(monkeypatch):
    monkeypatch.setenv("KNOTS_ALL_TOOLS", "1")
    assert len(server.exposed_tools()) == 7
    monkeypatch.delenv("KNOTS_ALL_TOOLS")
    monkeypatch.setenv("KNOTS_EXPLORER", "on")
    assert len(server.exposed_tools()) == 7


def test_legal_pages_are_503_until_configured(monkeypatch):
    with TestClient(server.create_mcp().streamable_http_app()) as c:
        assert c.get("/privacy").status_code == 503 and c.get("/terms").status_code == 503
        monkeypatch.setenv("KNOTS_OPERATOR_NAME", "Ada <b>Ltd</b>")
        monkeypatch.setenv("KNOTS_CONTACT_EMAIL", "ada@example.org")
        p, t = c.get("/privacy"), c.get("/terms")
        assert p.status_code == t.status_code == 200
        assert "Ada &lt;b&gt;Ltd&lt;/b&gt;" in p.text and "<b>Ltd" not in p.text      # escaped
        assert "ada@example.org" in t.text and "TMDB" in t.text


def test_privacy_text_follows_the_mode(monkeypatch, tmp_path):
    from knots import legal
    monkeypatch.setenv("KNOTS_OPERATOR_NAME", "A")
    monkeypatch.setenv("KNOTS_CONTACT_EMAIL", "a@b.co")
    live = legal.privacy(legal.settings())
    assert "Amazon Bedrock" in live
    idx = tmp_path / "i.json"
    idx.write_text('{"topics": []}')
    monkeypatch.setenv("KNOTS_INDEX", str(idx))
    fast = legal.privacy(legal.settings())
    assert "Bedrock" not in fast and "does not remember your" in fast
