"""Find where streaming stops: Gemini itself, the API, or something in between.

    python scripts/stream_check.py                                   # Gemini directly
    python scripts/stream_check.py --url http://localhost:8080       # + the app's stream
    python scripts/stream_check.py --url https://policy-api-xxx.run.app

Each line shows when a piece arrived. Many lines spread over time = streaming works at
that layer. One or two lines at the end = that layer (or something before it) buffers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

QUESTION = "Can I work from another country for two weeks?"


def gemini_direct() -> None:
    from google import genai
    from google.genai import types

    from app.config import get_settings

    s = get_settings()
    client = genai.Client(vertexai=True, project=s.project, location=s.location)
    config = types.GenerateContentConfig(temperature=s.temperature, max_output_tokens=400)
    if s.thinking_level not in ("", "default"):
        config.thinking_config = types.ThinkingConfig(
            thinking_level=types.ThinkingLevel(s.thinking_level.upper())
        )
    print(f"== Gemini directly ({s.chat_model}, {s.location}, thinking={s.thinking_level})")
    t = time.perf_counter()
    n = 0
    for chunk in client.models.generate_content_stream(
        model=s.chat_model,
        contents="In about 80 words, explain what a remote work policy usually covers.",
        config=config,
    ):
        text = chunk.text or ""
        n += 1
        print(
            f"  {time.perf_counter() - t:6.2f}s  chunk {n:2d}  {len(text):4d} chars  {text[:40]!r}"
        )
    print(f"  -> {n} chunks\n")


def app_stream(url: str) -> None:
    import httpx

    print(f"== App stream {url}/api/chat/stream")
    t = time.perf_counter()
    words = 0
    first = None
    with httpx.stream(
        "POST", f"{url.rstrip('/')}/api/chat/stream", json={"message": QUESTION}, timeout=120
    ) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            ev = json.loads(line[6:])
            now = time.perf_counter() - t
            if ev["type"] == "delta":
                words += 1
                first = first or now
                if words <= 5 or words % 10 == 0:
                    print(f"  {now:6.2f}s  word {words:3d}  {ev['text']!r}")
            else:
                print(f"  {now:6.2f}s  {ev['type']}  {ev.get('text', '')[:60]}")
    if first is not None:
        print(f"  -> {words} words between {first:.2f}s and {time.perf_counter() - t:.2f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="app base URL to test the SSE endpoint too")
    ap.add_argument("--skip-gemini", action="store_true")
    args = ap.parse_args()
    if not args.skip_gemini:
        gemini_direct()
    if args.url:
        app_stream(args.url)
