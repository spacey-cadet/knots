"""
Build the local index used by fast mode. Slow on purpose: run it from cron or by hand, never in a request.

    python scripts/build_index.py topics.txt          # one topic per line, e.g. "free will"

Uses the same .env keys as the server (Bedrock if configured, TMDB, arXiv, YouTube).
Topics that return nothing are skipped; an existing entry is then kept.
"""
import asyncio
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dotenv import load_dotenv  # noqa: E402

load_dotenv()
os.environ["KNOTS_FAST"] = "0"        # the build itself must use the live models and catalogs
from knots import catalogs, extraction, fastindex  # noqa: E402


async def main(topics_file: str) -> None:
    out = Path(fastindex.path())
    try:
        rows = {r["name"]: r for r in json.loads(out.read_text())["topics"]}
    except (OSError, ValueError, KeyError):
        rows = {}
    names = [t.strip() for t in Path(topics_file).read_text().splitlines() if t.strip()]
    for name in names:
        found, used = await extraction.extract([f"I have been curious about {name}."])
        if not found:
            print(f"skipped {name!r}: no interest extracted")
            continue
        interest = found[0]
        # the listed name must always be able to match, whatever the extractor called it
        interest.keywords = list(dict.fromkeys([name.lower(), *interest.keywords]))
        items = await catalogs.search_content([interest], include_videos=True, challenge=False)
        if not items:
            print(f"skipped {name!r}: catalogs returned nothing")
            continue
        rows[name] = {"name": name, "interest": interest.to_dict(), "items": [i.to_dict() for i in items]}
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps({"topics": list(rows.values())}))
        os.replace(tmp, out)
        print(f"{name!r}: {len(items)} items ({used})")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    asyncio.run(main(sys.argv[1]))
