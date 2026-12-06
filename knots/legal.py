"""
The privacy policy and terms pages (/privacy, /terms) that Amazon requires for a listing.

They are written from what the server really does, and the sections about memory and third-party calls change with
the mode (fast index or live). They stay unavailable (503) until KNOTS_OPERATOR_NAME and KNOTS_CONTACT_EMAIL are set,
so a policy with blanks is never published. KNOTS_COUNTRY, if set, names the governing law in the terms.
Not legal advice: have a lawyer read these before you publish.
"""
from __future__ import annotations

import html
import os

from . import fastmode

TMDB_NOTICE = "This product uses the TMDB API but is not endorsed or certified by TMDB."
UPDATED = "6 December 2026"

_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title} - Knots</title><style>
:root{{--bg:#fff;--fg:#1b1b1f;--mut:#5b5b66;--ln:#e3e3ea}}
@media(prefers-color-scheme:dark){{:root{{--bg:#16161a;--fg:#ececf1;--mut:#a0a0ad;--ln:#2e2e36}}}}
body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 system-ui,sans-serif}}
main{{max-width:42rem;margin:0 auto;padding:2rem 1rem 4rem}}h1{{font-size:1.6rem}}h2{{font-size:1.1rem;margin-top:2rem}}
p.m,footer{{color:var(--mut);font-size:.9rem}}footer{{border-top:1px solid var(--ln);margin-top:3rem;padding-top:1rem}}a{{color:inherit}}
</style></head><body><main><h1>{title}</h1><p class="m">Last updated {updated}</p>{body}
<footer>{tmdb}<br>Contact: <a href="mailto:{email}">{email}</a></footer></main></body></html>"""


def settings() -> dict | None:
    """The operator's details, or None until both required values are set."""
    name = os.environ.get("KNOTS_OPERATOR_NAME", "").strip()
    email = os.environ.get("KNOTS_CONTACT_EMAIL", "").strip()
    if not name or not email:
        return None
    return {"name": html.escape(name), "email": html.escape(email),
            "country": html.escape(os.environ.get("KNOTS_COUNTRY", "").strip())}


def _page(title: str, body: str, s: dict) -> str:
    return _PAGE.format(title=title, body=body, updated=UPDATED, email=s["email"], tmdb=html.escape(TMDB_NOTICE))


def privacy(s: dict) -> str:
    if fastmode.enabled():
        used = ("<p>To choose picks, Knots compares the words of your request with a list of subjects prepared in advance. "
                "That comparison runs on our own server. Your words are not sent to any other service, and they are not "
                "stored.</p><p>Knots does not build a profile of you in this version, and does not remember your "
                "conversations.</p>")
    else:
        used = ("<p>To choose picks, Knots works out the ideas in your words. To do that it sends your words to Amazon Web "
                "Services (Amazon Bedrock) and sends search terms to film, paper and video catalogues (TMDB, arXiv, "
                "OpenAlex and YouTube).</p><p>If you are signed in, Knots remembers your interests so it can suggest "
                "things later: a numerical summary of each conversation (not the words), and the themes it inferred. These "
                "can be sensitive, so they are treated as personal data. At most 500 conversations are kept per person.</p>")
    body = f"""<p>{s['name']} ("we") runs Knots, a service that suggests films, series, documentaries, videos and papers
that match what you are curious about. This page says what data it uses.</p>
<h2>What we use</h2>{used}
<h2>What we keep</h2>
<ul><li>A record that picks were shown: the time, an anonymous session code, the picks, and, if you are signed in, a
one-way scrambled form of your ID. We cannot read your Amazon or account ID from it.</li>
<li>Your verdict if you say a pick was good or not for you, linked to that scrambled ID.</li>
<li>Our web server may keep standard technical logs, such as the time of a request and the address it came from.</li></ul>
<p>We collect nothing about your Alexa devices or how you use them.</p>
<h2>How long</h2>
<p>We keep these records until you ask us to delete them. Records made while you were not signed in are anonymous, so we
cannot find them to delete them.</p>
<h2>Your choices</h2>
<p>Ask Alexa to "forget me" to delete everything linked to your ID, including your verdicts. You can also ask what we
hold about you. For anything else, write to <a href="mailto:{s['email']}">{s['email']}</a>.</p>
<h2>Who sees it</h2>
<p>We do not sell your data and we do not use it for advertising. Hosting providers process it for us on our behalf. We
will disclose it if the law requires.</p>
<h2>Children</h2><p>Knots is not directed at children under 13 and we do not knowingly collect their data.</p>
<h2>Changes</h2><p>If this page changes, the date above changes.</p>"""
    return _page("Privacy policy", body, s)


def terms(s: dict) -> str:
    law = (f"These terms are governed by the laws of {s['country']}." if s["country"] else
           "These terms are governed by the law of the place where we are established.")
    body = f"""<p>These terms cover your use of Knots, run by {s['name']} ("we").</p>
<h2>What Knots is</h2>
<p>Knots suggests films, series, documentaries, videos and papers. The suggestions are ideas, not advice, and we do not
promise they will suit you, be accurate or always be available. Knots only knows the subjects it has been prepared for, and
will say when it has no picks.</p>
<h2>Other people's content</h2>
<p>The titles, descriptions and links come from third parties such as TMDB, arXiv, OpenAlex and YouTube and belong to
them. We do not own, host or endorse them, and we are not responsible for them.</p>
<h2>Using it fairly</h2><p>Do not misuse the service, overload it, or try to break into it or reach other people's data.</p>
<h2>No warranty and limits</h2>
<p>Knots is provided "as is". To the extent the law allows, we are not liable for loss from using it or not being able to
use it.</p>
<h2>Your data</h2><p>See our <a href="/privacy">privacy policy</a>.</p>
<h2>Changes and law</h2><p>We may change these terms or the service; the date above shows the latest version. {law}</p>"""
    return _page("Terms of use", body, s)
