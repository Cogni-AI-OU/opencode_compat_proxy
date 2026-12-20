# OpenCode Compatibility Proxy

A FastAPI proxy that translates non-standard tool call formats (DeepSeek DSML,
Qwen XML/JSON) from LLM backends into OpenAI-compatible `tool_calls` structure,
enabling [OpenCode](https://opencode.ai) — and any other OpenAI-compatible client —
to work with models that output raw markup instead of structured JSON.

## Problem

Many open-source LLMs (DeepSeek, Qwen, and their fine-tunes) output tool calls as
raw XML or DSML tags embedded in the text content — for example:

```
<｜DSML｜tool_calls>
<name>search</name>
<parameters>{"query": "hello"}</parameters>
</｜DSML｜tool_calls>
```

OpenAI-compatible clients expect tool calls in structured JSON format (`tool_calls`
array in the response). Without a conversion layer, these models are incompatible
with function calling — clients cannot parse the raw markup, so they hang or treat
it as plain text, breaking any automated tool-call-driven agent loop.

This proxy sits between the client and the LLM backend, intercepts the response,
and converts raw markup into standard OpenAI `tool_calls` on the fly — without
modifying either the client or the model.

## Architecture

```
Client  →  Proxy (:9526)  →  LLM Backend (UPSTREAM_URL, e.g. :9527 / :8000 / https://api.venice.ai)
```

The proxy forwards requests to `UPSTREAM_URL + "/v1/chat/completions"` (and
`/v1/models`), preserves the client's `Authorization`/`User-Agent` headers, and
converts the response on the way back. Any non-chat endpoint is transparently
proxied through a catch-all route.

> **Important:** `UPSTREAM_URL` is a *base* URL — the proxy appends `/v1/...`
> itself. Do not include `/v1` or `/api/v1` (e.g. use
> `https://api.venice.ai`, not `https://api.venice.ai/api/v1`).

## Supported Tool Call Formats

| Format | Tags | Example |
|--------|------|---------|
| DeepSeek DSML name/parameters | `<｜DSML｜tool_calls>` | `<name>ls</name><parameters>{"path":"."}</parameters>` |
| DeepSeek DSML invoke/parameter | `<｜DSML｜tool_calls>` | `<｜DSML｜invoke name="ls"><｜DSML｜parameter name="path">.</｜DSML｜parameter></｜DSML｜invoke>` |
| DeepSeek V4 variants | `<｜｜DSML｜｜ calls>`, `<｜DSML｜ calls>`, `<｜DSML｜ invoke ...>` | double bars, `calls` tag, spaces after bar, curly quotes in attributes, extra attributes on `invoke` |
| Qwen XML | `<tool_call>` | `<name>ls</name><parameters>{"path":"."}</parameters>` or `<function=ls><parameter=path>.</parameter></function>` |
| Qwen JSON | `<tool_call>` | `{"name": "ls", "arguments": {"path": "."}}` |
| OpenAI standard | `tool_calls` array | Passed through unchanged |

See [docs/dsml.md](docs/dsml.md) for the DSML syntax, its degraded variants
seen in the wild, and the official DeepSeek references.

## Features

- **DeepSeek DSML** — detects and converts `<name>/<parameters>` and `<invoke>/<parameter>` formats, plus DeepSeek V4 variants (double bars, `calls` tag, whitespace after the bar, curly quotes in attributes, extra attributes on `invoke`)
- **Qwen XML/JSON** — converts `<tool_call>` blocks in all three shapes
- **Tools guard** — conversion only runs when the request actually offers `tools`; requests without tools are byte-for-byte passthrough (markup quoted in ordinary prose is never mistaken for a tool call)
- **Reasoning content** — tool blocks emitted in the `reasoning`/`reasoning_content` channel are also detected and converted; normal reasoning passes through natively with its field intact
- **Safe streaming** — content before a tool block is forwarded once (no duplication, no loss), raw chunks pass through untouched, converted arguments are streamed in 32-char chunks, and every stream ends with exactly one `finish_reason` chunk and `[DONE]`
- **False-positive fallback** — if a complete-looking block parses to nothing, the text is flushed as content and the stream continues instead of cutting off
- **Malformed-call retry** — if a complete-looking block parses to nothing and mentions an offered tool name, the proxy re-issues the upstream request once with format feedback (streaming and non-streaming) so the model can retry, instead of ending the turn silently
- **Auth forwarding** — `Authorization` and `User-Agent` are forwarded to upstream on both streaming and non-streaming paths and on `/v1/models`
- **Header handling** — hop-by-hop headers filtered; `content-type` is preserved; stale `content-encoding`/`content-length` are dropped from passthrough responses
- **Request sanitization** — strips known internal artifact blocks from history, normalizes empty assistant messages, drops empty `tools`, disables reasoning-content merging, keeps only `type=function` tools
- **Timeouts & pooling** — shared pooled `httpx` client with finite timeouts (`connect=10, read=600, write=60, pool=10`)
- **Native passthrough** — if upstream already outputs `delta.tool_calls`, it passes through unchanged

## Installation

```bash
git clone https://github.com/ladiossoop5star/opencode_compat_proxy.git
cd opencode_compat_proxy
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# for development / tests
pip install -r requirements-dev.txt
```

## Usage

### 1. Configure upstream backend

Set the `UPSTREAM_URL` environment variable (defaults to `http://127.0.0.1:9527`):

```bash
export UPSTREAM_URL="http://127.0.0.1:8000"   # base URL, no /v1 suffix
```

### 2. Start the proxy

```bash
python proxy.py
```

Or via uvicorn directly:

```bash
uvicorn proxy:app --host 0.0.0.0 --port 9526
```

### 3. Configure the client

OpenCode (`opencode.jsonc`):

```jsonc
"provider": {
    "my-model": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "My Model",
      "options": {
        "baseURL": "http://127.0.0.1:9526/v1",
        "apiKey": "dummy"
      },
      "models": {
        "my-model": {
          "name": "My Model",
          "limit": {
            "context": 32768,
            "output": 8192
          }
        }
      }
    }
  }
```

Zed (`settings.json`): add an `openai_compatible` provider with
`"api_url": "http://127.0.0.1:9526/v1"` and the model entries you want routed
through the proxy (model `name` must match the upstream model name — the proxy
passes `model` through unchanged).

### Run as a systemd service (optional)

```ini
[Unit]
Description=OpenCode Compat Proxy
After=network.target

[Service]
Type=simple
ExecStart=/path/to/venv/bin/python /path/to/proxy.py
WorkingDirectory=/path/to/project
Environment=UPSTREAM_URL=http://127.0.0.1:8000
Restart=always

[Install]
WantedBy=multi-user.target
```

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPSTREAM_URL` | `http://127.0.0.1:9527` | Base URL of the upstream LLM backend (no `/v1` suffix) |
| `PROXY_HOST` | `0.0.0.0` | Address to bind the proxy to |
| `PROXY_PORT` | `9526` | Port to listen on |

## How It Works (Streaming)

1. The proxy forwards the request to the upstream backend (base URL + `/v1/chat/completions`), preserving `Authorization`/`User-Agent`.
2. If the request has **no `tools`**, every SSE chunk is passed through untouched.
3. Otherwise each chunk is inspected:
   - reasoning deltas pass through natively (no tag rewriting);
   - text from both `reasoning`/`reasoning_content` and `content` is accumulated in a detection buffer;
   - while no tool marker is present, chunks are forwarded raw and the buffer only tracks what was already emitted;
   - when a DSML/Qwen marker starts (complete or partial across chunk boundaries), the safe prefix before the marker is emitted once and the buffer switches to tool-call mode.
4. When a complete tool block is present, the proxy parses it into structured `tool_calls` and emits:
   - function name + 32-char argument chunks,
   - a `finish_reason: "tool_calls"` chunk,
   - `[DONE]`, then closes the stream.
5. If the block parses to nothing (false positive), the buffered text is emitted as content and streaming continues normally.
6. Normal streams end with exactly one `finish_reason` chunk (upstream's if forwarded, else a synthetic `stop`) and `data: [DONE]`.

### Non-Streaming

The proxy checks `message.content` for a complete raw tool block (only when the
request offered `tools`). If found, it parses and converts it to `tool_calls`, sets
`content: null` and `finish_reason: "tool_calls"`.

## Testing

Unit tests (24 tests) use `pytest` and a stubbed `httpx.AsyncClient`:

```bash
venv/bin/python -m pytest tests/ -q
```

Manual checks (with the proxy running and an upstream configured):

```bash
# List models (forwards Authorization)
curl http://127.0.0.1:9526/v1/models

# Non-streaming chat
curl -s http://127.0.0.1:9526/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"hi"}]}'

# Streaming chat
curl -sN http://127.0.0.1:9526/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"hi"}],"stream":true}'

# Tool call test
curl -sN http://127.0.0.1:9526/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"my-model","messages":[{"role":"user","content":"list files"}],"stream":true,"tools":[{"type":"function","function":{"name":"ls","description":"List directory","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}}]}'
```

## License

MIT
