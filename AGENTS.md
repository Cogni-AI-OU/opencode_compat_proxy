# AGENTS.md — working in `opencode_compat_proxy`

Instructions for AI coding agents working on this repository.

## Project overview

A single-file FastAPI proxy (`proxy.py`) that sits between an OpenAI-compatible
client (OpenCode, Zed, curl, ...) and an LLM backend. It forwards requests to
`UPSTREAM_URL` and converts raw tool-call markup in the response (DeepSeek
DSML, Qwen XML/JSON) into standard OpenAI `tool_calls`.

Layout:

- `proxy.py` — the whole proxy (parsers, streaming loop, routes)
- `tests/test_proxy.py` — pytest suite (stubbed upstream, 24 tests)
- `tests/conftest.py` — adds repo root to `sys.path`
- `requirements.txt` — fastapi, httpx, uvicorn
- `requirements-dev.txt` — pytest
- `README.md` — user docs (keep in sync when behavior changes)

## Setup & commands

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt -r requirements-dev.txt

# run tests
venv/bin/python -m pytest tests/ -q

# syntax check (works without venv)
python3 -m py_compile proxy.py

# run the proxy
UPSTREAM_URL=http://127.0.0.1:8000 venv/bin/python proxy.py   # listens on 0.0.0.0:9526
```

`UPSTREAM_URL` is a **base** URL — the proxy appends `/v1/chat/completions` and
`/v1/models` itself. Do not include `/v1` or `/api/v1` (e.g.
`https://api.venice.ai`, not `https://api.venice.ai/api/v1`).

Env vars: `UPSTREAM_URL` (default `http://127.0.0.1:9527`), `PROXY_HOST`
(default `0.0.0.0`), `PROXY_PORT` (default `9526`).

## Code map (proxy.py)

Parsing / normalization:
- `_normalize_dsml_bars` — normalizes V4 variants (double bars, `calls` tag,
  whitespace after the bar prefix, curly quotes in attributes)
- `normalize_raw_tool_calls` — normalizes DSML pseudo-namespaces / bare
  `<tool_calls>` to canonical DSML before parsing
- `has_complete_raw_tool_block`, `has_any_dsml_prefix`, `find_raw_tool_start`,
  `_find_dsml_start`, `_marker_candidate_start` — detection helpers
- `parse_dsml_tool_calls`, `parse_qwen_xml_tool_calls`, `parse_raw_tool_calls`
- `make_tool_call`, `normalize_arg_value`

Response conversion:
- `convert_non_streaming_response(body, convert=True)`
- `sse_json`
- `build_stream_tool_call_chunks` (32-char argument chunks)
- `_make_content_sse`
- `stream_with_sections(upstream_req, forwarded_for="", auth_header=None, user_agent=None)`
- `proxy()` (`/v1/chat/completions`), `models_list()` (`/v1/models`),
  `catch_all_proxy()`

Request sanitization (before forwarding): `_sanitize_chat_internal_artifact_history`,
`_normalize_assistant_messages`, `_drop_empty_tools`,
`_disable_responses_reasoning_merge`, plus tools filtered to `type == "function"`.

## Invariants & gotchas

1. **Tools guard** — DSML conversion only runs when the request actually offers
   `tools` (`convert_tools`). Requests without tools are byte-for-byte passthrough.
   Do not remove this guard: markup quoted in ordinary content (prose discussing
   this proxy) would otherwise be mistaken for a real tool call.
2. **`emitted` offset** — in `stream_with_sections`, `buffer` accumulates text from
   both `reasoning`/`reasoning_content` and `content`, and `emitted` tracks how many
   chars of `buffer` have already been forwarded. When a marker is detected, only
   the safe prefix (`buffer[emitted:safe]` / `buffer[emitted:idx]`) may be emitted.
   Never assign `emitted = len(buffer)` unless everything up to there was really sent.
3. **Reasoning** — reasoning deltas pass through natively (no `<think>` tag wrapping)
   and are **also** inspected for tool markers (models sometimes emit the DSML block
   in the reasoning channel).
4. **Stream terminator** — every stream must end with exactly one `finish_reason`
   chunk (`sent_finish` tracks whether upstream's finish chunk was forwarded) and
   `data: [DONE]`. The DSML tool-call path emits its own finish (from
   `build_stream_tool_call_chunks`) + `[DONE]` and returns.
5. **False positives** — a complete-looking block that parses to nothing must fall
   back to content (flush buffer, reset `buffer/emitted/dsml_mode`) and keep
   streaming, never cut the stream with `[DONE]`.
6. **Headers** — `content-type` is NOT hop-by-hop (must be preserved);
   `RESPONSE_SKIP` additionally drops `content-encoding` for passthrough responses
   that httpx already decompressed. `Authorization` / `User-Agent` are forwarded on
   the streaming path and on `/v1/models`.
7. **No literal DSML in prose when testing behind the proxy** — if a model is run
   through this proxy with tools enabled, writing literal DSML markup in its visible
   message can be detected as a real tool block. In code/tests, build markers via
   `chr(0xFF5C)` (`BAR`) instead of typing fullwidth characters.
8. **No new runtime deps** — keep to fastapi/httpx/uvicorn; pytest is dev-only.
9. **`build_stream_tool_call_chunks`** — each tool call gets its own `index`;
   the final chunk carries `finish_reason: "tool_calls"`.
10. **`sse_json`** accepts `data:` with or without a following space.

## Testing

- Unit tests: `venv/bin/python -m pytest tests/ -q` — stub `httpx.AsyncClient`
  via `monkeypatch.setattr(proxy.httpx, "AsyncClient", ...)`; helpers `collect`,
  `events`, `content_text`, `FakeClient`, `FakeResp` in `tests/test_proxy.py`.
- Add a regression test for every bug fix (e.g. reasoning-carried DSML, prefix +
  marker in one chunk, block in a single chunk, extra attributes on `invoke`).
- For end-to-end HTTP checks without an API key: run a small mock upstream
  (`http.server`) on one port and a second proxy instance with
  `UPSTREAM_URL=... PROXY_PORT=9528 venv/bin/python proxy.py`, then `curl` it.
- When checking the live proxy, inspect `/tmp/opencode_compat_proxy.log` for
  `WARNING`/`ERROR` lines (parse failures, false-positive fallbacks).

## Commit style

Concise imperative subject; keep changes minimal and focused. Update `README.md`
when behavior or configuration changes.