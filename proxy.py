#!/usr/bin/env python3
"""OpenAI-compatible tool-call compatibility proxy.

Converts DeepSeek DSML and Qwen XML raw tool calls into standard
OpenAI tool_calls format. Sits between opencode (port 9526) and
llama.cpp (port 8000).
"""

import asyncio
import contextlib
import html
import json
import logging
import os
import re
import uuid

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger("proxy")

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

UPSTREAM = os.environ.get("UPSTREAM_URL", "http://127.0.0.1:9527")
HOST = os.environ.get("PROXY_HOST", "0.0.0.0")
PORT = int(os.environ.get("PROXY_PORT", "9526"))

HOP_BY_HOP = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
    "content-length",
})

# Skipped when copying upstream response headers: the body was already
# decompressed by httpx, so stale length/encoding would corrupt the reply.
RESPONSE_SKIP = HOP_BY_HOP | {"content-encoding"}

HTTP_TIMEOUT = httpx.Timeout(connect=30.0, read=600.0, write=60.0, pool=10.0)

DSML_BAR = chr(0xFF5C)
DSML_OPEN = "<" + DSML_BAR + "DSML" + DSML_BAR + "tool_calls>"
DSML_CLOSE = "</" + DSML_BAR + "DSML" + DSML_BAR + "tool_calls>"
DSML_OPEN_ALT = "<|DSML|tool_calls>"
DSML_CLOSE_ALT = "</|DSML|tool_calls>"
DSML_TAG_PREFIX = "<" + DSML_BAR + "DSML" + DSML_BAR
DSML_CLOSE_PREFIX = "</" + DSML_BAR + "DSML" + DSML_BAR
DSML_TAG_PREFIX_ALT = "<|DSML|"
DSML_CLOSE_PREFIX_ALT = "</|DSML|"

RAW_TOOL_OPEN_MARKERS = (
    DSML_OPEN,
    "<DSML>tool_calls>",
    "<tool_calls>",
    "<tool_calls",
    "<tool_call>",
    "<tool_call",
)

RAW_TOOL_FRAGMENT_MARKERS = RAW_TOOL_OPEN_MARKERS + (
    DSML_CLOSE,
    DSML_TAG_PREFIX + "invoke",
    DSML_TAG_PREFIX + "parameter",
    DSML_TAG_PREFIX + "system-reminder",
    DSML_CLOSE_PREFIX + "invoke",
    DSML_CLOSE_PREFIX + "parameter",
    DSML_CLOSE_PREFIX + "tool_calls",
    DSML_CLOSE_PREFIX + "system-reminder",
    "<DSML:",
    "</DSML:",
    "<|DSML|invoke",
    "<|DSML|parameter",
    "<|DSML|system-reminder",
    "</|DSML|invoke",
    "</|DSML|parameter",
    "</|DSML|tool_calls",
    "</|DSML|system-reminder",
    "<|DSML|calls",
    "</|DSML|calls",
    "<||DSML||calls",
    "</||DSML||calls",
    "<" + DSML_BAR + "DSML" + DSML_BAR + "calls",
    "</" + DSML_BAR + "DSML" + DSML_BAR + "calls",
    "<" + DSML_BAR + DSML_BAR + "DSML" + DSML_BAR + DSML_BAR + "calls",
    "</" + DSML_BAR + DSML_BAR + "DSML" + DSML_BAR + DSML_BAR + "calls",
    "<dcp-system-reminder>",
    "</dcp-system-reminder>",
    "<dcp-message-id>",
    "</dcp-message-id>",
    "</tool_calls>",
    "</tool_call>",
)

INTERNAL_LEAK_SENTINELS = (
    "Active compressed blocks in this session:",
    "If your selected compression range includes any listed block",
    "required placeholder exactly once in the summary using",
)

_INTERNAL_ARTIFACT_BLOCK_PATTERNS = (
    re.compile(
        r"<dcp-system-reminder\b[^>]*>.*?(?:</dcp-system-reminder>|</\uff5cDSML\uff5csystem-reminder>|</\|DSML\|system-reminder>)",
        re.DOTALL,
    ),
    re.compile(
        r"<system-reminder\b[^>]*>.*?</system-reminder>",
        re.DOTALL,
    ),
    re.compile(
        r"<(?:\uff5cDSML\uff5c|\|DSML\|)system-reminder\b[^>]*>.*?</(?:\uff5cDSML\uff5c|\|DSML\|)system-reminder>",
        re.DOTALL,
    ),
    re.compile(
        r"<dcp-message-id\b[^>]*>.*?</dcp-message-id>",
        re.DOTALL,
    ),
)

SECTION_SIZE = 32
GUARD_SECTIONS = 2


def normalize_raw_tool_calls(text):
    """Normalize various DSML/Qwen XML formats to standard <｜DSML｜tool_calls> format."""
    bar = DSML_BAR
    text = _normalize_dsml_bars(text)
    # Format 1: <DSML>tool_calls> (DSML pseudo-namespace without bars)
    if "<DSML>tool_calls>" in text:
        text = text.replace("<DSML>tool_calls>", "<" + bar + "DSML" + bar + "tool_calls>")
        text = re.sub(r'</DSML[:\s]+tool_calls\s*>', "</" + bar + "DSML" + bar + "tool_calls>", text)
        text = re.sub(r'<DSML[:\s]+(invoke)\s+', "<" + bar + "DSML" + bar + r"\1 ", text)
        text = re.sub(r'<DSML[:\s]+(parameter)\s+', "<" + bar + "DSML" + bar + r"\1 ", text)
        text = re.sub(r'</DSML[:\s]+(invoke|parameter)\s*>', "</" + bar + "DSML" + bar + r"\1>", text)
    # Format 2: <tool_calls> (bare XML, no DSML prefix)
    elif "<tool_calls>" in text and "</tool_calls>" in text:
        text = text.replace("<tool_calls>", "<" + bar + "DSML" + bar + "tool_calls>")
        text = text.replace("</tool_calls>", "</" + bar + "DSML" + bar + "tool_calls>")
        text = re.sub(r'<invoke\s+', "<" + bar + "DSML" + bar + "invoke ", text)
        text = re.sub(r'</invoke\s*>', "</" + bar + "DSML" + bar + "invoke>", text)
        text = re.sub(r'<parameter\s+', "<" + bar + "DSML" + bar + "parameter ", text)
        text = re.sub(r'</parameter\s*>', "</" + bar + "DSML" + bar + "parameter>", text)
    return text

app = FastAPI()

# Shared client with connection pooling; closed on shutdown.
HTTP_CLIENT = httpx.AsyncClient(timeout=HTTP_TIMEOUT)


@app.on_event("shutdown")
async def _shutdown():
    await HTTP_CLIENT.aclose()


def strip_hop_by_hop_headers(headers):
    return {k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP}


def upstream_response_headers(resp):
    return {k: v for k, v in resp.headers.items() if k.lower() not in RESPONSE_SKIP}


def normalize_arg_value(val):
    if isinstance(val, str):
        val = html.unescape(val)
        try:
            parsed = json.loads(val)
            if isinstance(parsed, (dict, list)):
                return json.dumps(parsed, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError):
            pass
        return val
    return json.dumps(val, ensure_ascii=False)


def make_tool_call(name, arguments, call_id=None):
    return {
        "id": call_id or "call_" + uuid.uuid4().hex[:24],
        "type": "function",
        "function": {
            "name": name,
            "arguments": normalize_arg_value(arguments),
        },
    }


def _normalize_dsml_bars(text):
    # Models sometimes emit curly quotes in DSML attributes; normalize them
    # (1:1 replacements, so buffer indices stay valid).
    text = (
        text.replace("\u201c", '"').replace("\u201d", '"')
        .replace("\u2018", "'").replace("\u2019", "'")
    )
    # DeepSeek V4 style: double bars and/or "calls" instead of "tool_calls"
    def _v4(m):
        return ("</" if m.group(0).startswith("</") else "<") \
            + DSML_BAR + "DSML" + DSML_BAR + "tool_calls>"
    text = re.sub(r"</?(?:[\uff5c|]{2}|[\uff5c|])?\s*DSML[\uff5c|]{1,2}\s*(?:tool_)?calls\s*>", _v4, text)
    # Collapse whitespace between the bar prefix and the tag name:
    # the V4/variant formats put a space before invoke/parameter/etc.
    text = re.sub(r"([</](?:[\uff5c|]{1,2})?\s*DSML[\uff5c|]{1,2})\s+", r"\1", text)
    return (
        text.replace(DSML_OPEN_ALT, DSML_OPEN)
        .replace(DSML_CLOSE_ALT, DSML_CLOSE)
        .replace(DSML_TAG_PREFIX_ALT + "invoke", DSML_TAG_PREFIX + "invoke")
        .replace(DSML_TAG_PREFIX_ALT + "parameter", DSML_TAG_PREFIX + "parameter")
        .replace(DSML_TAG_PREFIX_ALT + "system-reminder", DSML_TAG_PREFIX + "system-reminder")
        .replace(DSML_CLOSE_PREFIX_ALT + "invoke", DSML_CLOSE_PREFIX + "invoke")
        .replace(DSML_CLOSE_PREFIX_ALT + "parameter", DSML_CLOSE_PREFIX + "parameter")
        .replace(DSML_CLOSE_PREFIX_ALT + "system-reminder", DSML_CLOSE_PREFIX + "system-reminder")
    )


def has_complete_raw_tool_block(text, tool_names=None):
    """True only when an opening marker is followed by a matching close.

    A stray close marker *before* the open (e.g. a quoted fragment in prose or
    a reasoning/text boundary artifact) must not count as complete.
    """
    text = _normalize_dsml_bars(text)
    if tool_names:
        call_re, _ = _named_args_regexes(tool_names)
        if call_re is not None and call_re.search(text):
            return True
    if re.search(re.escape(DSML_OPEN) + r".*?" + re.escape(DSML_CLOSE), text, re.DOTALL):
        return True
    if re.search(r"<DSML>\s*tool_calls\s*>.*?</DSML[:\s]+tool_calls\s*>", text, re.DOTALL):
        return True
    if re.search(r"<tool_calls\s*>.*?</tool_calls\s*>", text, re.DOTALL):
        return True
    if re.search(r"<tool_call>.*?</tool_call>", text, re.DOTALL):
        return True
    if _BARE_CALL_RE.search(text):
        return True
    if _FC_CALL_RE.search(text):
        return True
    return False


def _first_marker_index(text, markers):
    indexes = [idx for marker in markers if (idx := text.find(marker)) != -1]
    return min(indexes) if indexes else -1


def _orphan_fragment_start(text, marker_idx):
    for sentinel in INTERNAL_LEAK_SENTINELS:
        idx = text.rfind(sentinel, 0, marker_idx)
        if idx != -1:
            return text.rfind("\n", 0, idx) + 1
    return 0


def find_raw_tool_start(text):
    text = _normalize_dsml_bars(text)
    open_idx = _first_marker_index(text, RAW_TOOL_OPEN_MARKERS)
    fragment_idx = _first_marker_index(text, RAW_TOOL_FRAGMENT_MARKERS)
    if open_idx != -1 and (fragment_idx == -1 or open_idx <= fragment_idx):
        return open_idx
    if fragment_idx != -1:
        return _orphan_fragment_start(text, fragment_idx)
    return len(text)


def has_any_dsml_prefix(text, tool_names=None):
    if not text:
        return False
    text = _normalize_dsml_bars(text)
    if tool_names:
        _, start_re = _named_args_regexes(tool_names)
        if start_re is not None and start_re.search(text):
            return True
    if _BARE_START_RE.search(text):
        return True
    if _FC_START_RE.search(text):
        return True
    for marker in RAW_TOOL_FRAGMENT_MARKERS:
        if marker in text:
            return True
    tail = text[-150:] if len(text) > 150 else text
    for marker in RAW_TOOL_FRAGMENT_MARKERS:
        max_size = min(len(tail), len(marker) - 1)
        for size in range(max_size, 2, -1):
            if marker.startswith(tail[-size:]):
                return True
    return False


def _parse_dsml_block(block, results):
    # Format 1: <name>fn</name><parameters>...</parameters>
    for tc in re.finditer(
        r"<name>\s*(.*?)\s*</name>.*?<parameters>\s*(.*?)\s*</parameters>",
        block,
        re.DOTALL,
    ):
        results.append(make_tool_call(tc.group(1).strip(), tc.group(2).strip()))

    # Format 2: <DSML invoke name="fn"><DSML parameter name="k" string="t">v</DSML parameter></DSML invoke>
    invoke_pat = re.escape("<" + DSML_BAR + "DSML" + DSML_BAR + "invoke") + r'\s+names?="([^"]+)"[^>]*>'
    for inv in re.finditer(invoke_pat, block):
        fn_name = inv.group(1)
        after_invoke = block[inv.end():]
        end_invoke = re.search(re.escape("</" + DSML_BAR + "DSML" + DSML_BAR + "invoke>"), after_invoke)
        if not end_invoke:
            continue
        param_block = after_invoke[:end_invoke.start()]
        params = {}
        for p in re.finditer(
            re.escape("<" + DSML_BAR + "DSML" + DSML_BAR + "parameter") +
            r'\s+name="([^"]+)"\s*(?:string="[^"]*"\s*)?' +
            r">(.*?)</" + DSML_BAR + "DSML" + DSML_BAR + "parameter>",
            param_block,
            re.DOTALL,
        ):
            params[p.group(1)] = p.group(2).strip()
        results.append(make_tool_call(fn_name, json.dumps(params, ensure_ascii=False)))


def parse_dsml_tool_calls(text, allow_unclosed=False):
    results = []
    for m in re.finditer(
        re.escape(DSML_OPEN) + r"(.*?)" + re.escape(DSML_CLOSE), text, re.DOTALL
    ):
        _parse_dsml_block(m.group(1), results)
    if not results and allow_unclosed and DSML_OPEN in text:
        # Stream ended before the close tag: parse the tail as a block.
        idx = text.rfind(DSML_OPEN)
        _parse_dsml_block(text[idx + len(DSML_OPEN):], results)
    return results


def parse_qwen_xml_tool_calls(text):
    results = []
    for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.DOTALL):
        block = m.group(1)
        # Format A: <name>fn</name><parameters>...</parameters>
        name_m = re.search(r"<name>\s*(.*?)\s*</name>", block, re.DOTALL)
        args_m = re.search(r"<parameters>\s*(.*?)\s*</parameters>", block, re.DOTALL)
        if name_m:
            results.append(make_tool_call(
                name_m.group(1).strip(),
                (args_m.group(1).strip() if args_m else "{}"),
            ))
            continue
        # Format B: <function=fn><parameter=k>v</parameter></function>
        func_m = re.search(r"<function=([^>]+)>(.*?)</function>", block, re.DOTALL)
        if func_m:
            fn_name = func_m.group(1).strip()
            param_block = func_m.group(2)
            params = {}
            for p in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", param_block, re.DOTALL):
                params[p.group(1).strip()] = p.group(2).strip()
            results.append(make_tool_call(
                fn_name,
                json.dumps(params, ensure_ascii=False)
            ))
            continue
        # Format C: {"name": "fn", "arguments": {...}} (Qwen JSON variant)
        try:
            obj = json.loads(block)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("parameters", obj.get("input", {})))
            results.append(make_tool_call(obj["name"], args))
    return results


# Malformed "bare" tool-call markup: the model sometimes drops the DSML
# namespace entirely and writes <toolname><parameter name="...">...</toolname>.
_BARE_CALL_RE = re.compile(
    r"<([a-z][a-z0-9_]*)\s*>\s*"
    r"((?:<parameter\s+name=[\"'\u201c\u201d][^\"'\u201c\u201d]*[\"'\u201c\u201d][^>]*>"
    r".*?</parameter>\s*)+)</\1\s*>",
    re.DOTALL | re.IGNORECASE,
)
_BARE_START_RE = re.compile(
    r"<([a-z][a-z0-9_]*)\s*>\s*<parameter\s+name=[\"'\u201c\u201d]",
    re.IGNORECASE,
)

def parse_bare_xml_tool_calls(text):
    results = []
    for m in _BARE_CALL_RE.finditer(text):
        params = {}
        for p in re.finditer(
            r"<parameter\s+name=[\"'\u201c\u201d]([^\"'\u201c\u201d]*)[\"'\u201c\u201d][^>]*>(.*?)</parameter>",
            m.group(2),
            re.DOTALL,
        ):
            params[p.group(1)] = p.group(2)
        results.append(make_tool_call(m.group(1), json.dumps(params, ensure_ascii=False)))
    return results


# Anthropic/OpenAI-style XML calls emitted as plain text by some models:
# <function_calls><invoke name="tool"><parameter name="k">v</parameter></invoke></function_calls>
_FC_CALL_RE = re.compile(
    r"<function_calls>\s*((?:<invoke\s+name=[\"'\u201c\u201d][^\"'\u201c\u201d]*[\"'\u201c\u201d][^>]*>.*?</invoke>\s*)+)</function_calls>",
    re.DOTALL | re.IGNORECASE,
)
_FC_INVOKE_RE = re.compile(
    r"<invoke\s+names?=[\"'\u201c\u201d]([^\"'\u201c\u201d]*)[\"'\u201c\u201d][^>]*>(.*?)</invoke>",
    re.DOTALL | re.IGNORECASE,
)
_FC_PARAM_RE = re.compile(
    r"<parameter\s+name=[\"'\u201c\u201d]([^\"'\u201c\u201d]*)[\"'\u201c\u201d][^>]*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)
_FC_START_RE = re.compile(r"<function_calls>\s*<invoke\b|<invoke\s+name=", re.IGNORECASE)


def parse_function_calls_invokes(text):
    results = []
    for m in _FC_CALL_RE.finditer(text):
        results.extend(_fc_invokes(m.group(1)))
    if not results:
        # tolerate unwrapped <invoke ...> blocks too
        results.extend(_fc_invokes(text))
    return results


def _fc_invokes(block):
    out = []
    for inv in _FC_INVOKE_RE.finditer(block):
        params = {}
        for p in _FC_PARAM_RE.finditer(inv.group(2)):
            params[p.group(1)] = p.group(2)
        out.append(make_tool_call(inv.group(1), json.dumps(params, ensure_ascii=False)))
    return out


def _named_args_regexes(tool_names):
    """Build regexes for <tool>...<arg>v</arg>...</tool> calls (whitelist)."""
    names = sorted({n for n in (tool_names or []) if isinstance(n, str) and n}, key=len, reverse=True)
    if not names:
        return None, None
    alt = "|".join(re.escape(n) for n in names)
    call = re.compile(
        r"<(" + alt + r")\s*>\s*"
        r"((?:<([a-z][a-z0-9_-]*)\s*>.*?</\3\s*>\s*)+)"
        r"</\1\s*>",
        re.DOTALL | re.IGNORECASE,
    )
    start = re.compile(r"<(?:" + alt + r")(?:\s*>)?", re.IGNORECASE)
    return call, start


def parse_named_args_tool_calls(text, tool_names=None):
    call_re, _ = _named_args_regexes(tool_names)
    if call_re is None:
        return []
    results = []
    for m in call_re.finditer(text):
        params = {}
        for p in re.finditer(
            r"<([a-z][a-z0-9_-]*)\s*>(.*?)</\1\s*>", m.group(2),
            re.DOTALL | re.IGNORECASE,
        ):
            params[p.group(1)] = p.group(2)
        results.append(make_tool_call(m.group(1), json.dumps(params, ensure_ascii=False)))
    return results


def parse_raw_tool_calls(text, tool_names=None, allow_unclosed=False):
    tc = parse_dsml_tool_calls(text, allow_unclosed=allow_unclosed)
    if tc:
        return tc
    tc = parse_qwen_xml_tool_calls(text)
    if tc:
        return tc
    tc = parse_bare_xml_tool_calls(text)
    if tc:
        return tc
    tc = parse_function_calls_invokes(text)
    if tc:
        return tc
    if tool_names:
        tc = parse_named_args_tool_calls(text, tool_names)
        if tc:
            return tc
    # tool block found but nothing parsed — log the block for debugging
    if has_complete_raw_tool_block(text, tool_names):
        log.warning("parse_raw_tool_calls failed on: %s", text[:800])
    return []


def collect_text_fields(delta):
    parts = []
    for field in ("content", "reasoning_content", "reasoning"):
        val = delta.get(field)
        if isinstance(val, str) and val:
            parts.append(val)
    return "".join(parts)


def _non_stream_malformed(body, tool_names):
    """True if the response has a complete-looking block that parses to nothing."""
    try:
        msg = body["choices"][0].get("message", {}) or {}
    except Exception:
        return False
    if msg.get("tool_calls"):
        return False
    content = msg.get("content") or ""
    if not content or not tool_names:
        return False
    if not _mentions_tool(content, tool_names):
        return False
    if not has_complete_raw_tool_block(content, tool_names):
        return False
    return not parse_raw_tool_calls(normalize_raw_tool_calls(content), tool_names)


def convert_non_streaming_response(body, convert=True, tool_names=None):
    msg = body.get("choices", [{}])[0].get("message", {})
    content = msg.get("content", "") or ""
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        log.info("Upstream already has tool_calls: %s", json.dumps(tool_calls, ensure_ascii=False)[:500])
    if not tool_calls and content and convert:
        if DSML_CLOSE in content or "</tool_calls>" in content or "</tool_call>" in content:
            log.info("Raw tool close tag found in content (len=%d): %s", len(content), content[:500])
        if has_complete_raw_tool_block(content, tool_names):
            normalized = normalize_raw_tool_calls(content)
            tool_calls = parse_raw_tool_calls(normalized, tool_names)
            if tool_calls:
                log.info("Converted %d tool_calls from non-stream content", len(tool_calls))
                msg["tool_calls"] = tool_calls
                msg["content"] = None
                body["choices"][0]["finish_reason"] = "tool_calls"
            else:
                log.warning("has_complete_raw_tool_block true but parse empty! block=[%s]", content[:600])
    return body


def _strip_internal_artifacts_from_history_text(text):
    cleaned = text
    for pattern in _INTERNAL_ARTIFACT_BLOCK_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned


_DEGEN_LT_RUN_RE = re.compile(r"(?:<[ \t\r\n]*){20,}")
_GARBLED_CLOSE_TAG_RE = re.compile(r"</[^\x00-\x7F]{1,8}>")


def _strip_degenerate_repetition(text):
    """Remove sampling-collapse runs (many lone '<' chars, garbled close tags)."""
    if not isinstance(text, str) or "<" not in text:
        return text
    cleaned = _GARBLED_CLOSE_TAG_RE.sub("", text)
    cleaned = _DEGEN_LT_RUN_RE.sub("", cleaned)
    return cleaned


def _sanitize_degenerate_repetition_history(payload):
    """Strip degenerate repetition from history so the model stops echoing it."""
    if not isinstance(payload, dict):
        return
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return
    changed = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        for key in ("content", "reasoning_content", "reasoning"):
            val = message.get(key)
            if isinstance(val, str):
                cleaned = _strip_degenerate_repetition(val)
                if cleaned != val:
                    message[key] = cleaned
                    changed += 1
            elif isinstance(val, list):
                for part in val:
                    if not isinstance(part, dict):
                        continue
                    for tk in ("text", "input_text"):
                        s = part.get(tk)
                        if isinstance(s, str):
                            cleaned = _strip_degenerate_repetition(s)
                            if cleaned != s:
                                part[tk] = cleaned
                                changed += 1
    if changed:
        log.warning("stripped degenerate repetition from history fields=%s", changed)


def _sanitize_content_text_parts(content):
    if isinstance(content, str):
        cleaned = _strip_internal_artifacts_from_history_text(content)
        return cleaned, cleaned != content
    if not isinstance(content, list):
        return content, False
    changed = False
    new_content = []
    for part in content:
        if not isinstance(part, dict):
            new_content.append(part)
            continue
        text_key = None
        for candidate in ("text", "input_text"):
            if isinstance(part.get(candidate), str):
                text_key = candidate
                break
        if text_key is None:
            new_content.append(part)
            continue
        cleaned = _strip_internal_artifacts_from_history_text(part[text_key])
        if cleaned != part[text_key]:
            changed = True
            if not cleaned.strip():
                continue
            new_part = dict(part)
            new_part[text_key] = cleaned
            new_content.append(new_part)
        else:
            new_content.append(part)
    return new_content, changed


def _sanitize_chat_internal_artifact_history(payload):
    if not isinstance(payload, dict):
        return
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return
    changed_parts = 0
    removed_messages = 0
    sanitized_messages = []
    for message in messages:
        if not isinstance(message, dict):
            sanitized_messages.append(message)
            continue
        content = message.get("content")
        cleaned_content, changed = _sanitize_content_text_parts(content)
        if not changed:
            sanitized_messages.append(message)
            continue
        changed_parts += 1
        if isinstance(cleaned_content, str) and not cleaned_content.strip():
            removed_messages += 1
            continue
        if isinstance(cleaned_content, list) and not cleaned_content:
            removed_messages += 1
            continue
        new_message = dict(message)
        new_message["content"] = cleaned_content
        sanitized_messages.append(new_message)
    if changed_parts or removed_messages:
        payload["messages"] = sanitized_messages
        log.warning(
            "sanitized internal artifact history removed=%s changed=%s",
            removed_messages, changed_parts,
        )


def _normalize_assistant_messages(messages):
    for msg in messages or []:
        if not isinstance(msg, dict) or msg.get("role") != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, list):
            has_text_or_tool = False
            for part in content:
                if not isinstance(part, dict):
                    continue
                t = part.get("type")
                if t == "tool_use":
                    has_text_or_tool = True
                    break
                if t == "text" and str(part.get("text") or "").strip():
                    has_text_or_tool = True
                    break
            if not has_text_or_tool:
                content.append({"type": "text", "text": "."})
            continue
        if not content and not msg.get("tool_calls"):
            msg["content"] = "."


def _drop_empty_tools(payload):
    if not isinstance(payload, dict):
        return
    if isinstance(payload.get("tools"), list) and not payload["tools"]:
        payload.pop("tools", None)
        payload.pop("tool_choice", None)
    optional_params = payload.get("optional_params")
    if isinstance(optional_params, dict):
        if isinstance(optional_params.get("tools"), list) and not optional_params["tools"]:
            optional_params.pop("tools", None)


def _disable_responses_reasoning_merge(payload):
    if not isinstance(payload, dict):
        return
    payload["merge_reasoning_content_in_choices"] = False
    optional_params = payload.get("optional_params")
    if isinstance(optional_params, dict):
        optional_params["merge_reasoning_content_in_choices"] = False


def sse_json(line):
    if not line.startswith("data:"):
        return None
    payload = line[len("data:"):].lstrip()
    if payload.strip() == "[DONE]":
        return {"done": True}
    try:
        return json.loads(payload)
    except (json.JSONDecodeError, ValueError):
        return {"raw": payload, "done": False}


def build_stream_tool_call_chunks(tool_calls, chunk_id, model):
    chunks = []
    for tc_index, tc in enumerate(tool_calls):
        tc_id = tc["id"]
        fn = tc["function"]
        chunks.append({
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": tc_index,
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": fn["name"], "arguments": ""},
                }]},
                "finish_reason": None,
            }],
        })
        args = fn["arguments"]
        chunk_size = 32
        for i in range(0, len(args), chunk_size):
            chunks.append({
                "id": chunk_id,
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {"tool_calls": [{
                        "index": tc_index,
                        "function": {"arguments": args[i:i + chunk_size]},
                    }]},
                    "finish_reason": None,
                }],
            })
    chunks.append({
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "tool_calls",
        }],
    })
    return chunks


def _make_content_sse(chunk_id, model, text):
    return "data: " + json.dumps({
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": {"content": text}}],
    }, ensure_ascii=False) + "\n\n"


def _make_delta_sse(chunk_id, model, delta):
    return "data: " + json.dumps({
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta}],
    }, ensure_ascii=False) + "\n\n"


def _find_dsml_start(text):
    return find_raw_tool_start(text)


_OPEN_MARKER_RE = re.compile(
    r"<(?:[\uff5c|]{2}|[\uff5c|])?\s*DSML[\uff5c|]{1,2}\s*(?:tool_)?calls\s*>"
    r"|<DSML>\s*tool_calls\s*>"
    r"|<tool_calls\s*>"
    r"|<tool_call>"
)


def _ends_with_partial_marker(text):
    """True if text ends with a proper prefix of any tool marker."""
    norm = _normalize_dsml_bars(text)
    tail = norm[-150:]
    for marker in RAW_TOOL_FRAGMENT_MARKERS:
        max_size = min(len(tail), len(marker) - 1)
        for size in range(max_size, 2, -1):
            if marker.startswith(tail[-size:]):
                return True
    return False


def _find_open_marker_start(text, tool_names=None):
    """Position of the first opening tool marker in raw text (or len(text))."""
    starts = []
    m = _OPEN_MARKER_RE.search(text)
    if m:
        starts.append(m.start())
    m = _BARE_START_RE.search(text)
    if m:
        starts.append(m.start())
    m = re.search(r"<function_calls>", text, re.IGNORECASE)
    if m:
        starts.append(m.start())
    m = _FC_INVOKE_RE.search(text)
    if m:
        starts.append(m.start())
    if tool_names:
        _, start_re = _named_args_regexes(tool_names)
        if start_re is not None:
            m = start_re.search(text)
            if m:
                starts.append(m.start())
    return min(starts) if starts else len(text)


def _marker_candidate_start(text, tool_names=None):
    """Start offset of the earliest DSML marker (complete or partial tail).

    Everything before this offset is safe to emit as content.
    """
    norm = _normalize_dsml_bars(text)
    best = len(norm)
    mb = _BARE_START_RE.search(norm)
    if mb and mb.start() < best:
        best = mb.start()
    mf = _FC_START_RE.search(norm)
    if mf and mf.start() < best:
        best = mf.start()
    if tool_names:
        _, start_re = _named_args_regexes(tool_names)
        if start_re is not None:
            m = start_re.search(norm)
            if m and m.start() < best:
                best = m.start()
    for marker in RAW_TOOL_FRAGMENT_MARKERS:
        i = norm.find(marker)
        if i != -1 and i < best:
            best = i
    tail = norm[-64:]
    for marker in RAW_TOOL_FRAGMENT_MARKERS:
        for size in range(min(len(marker) - 1, len(tail)), 2, -1):
            if marker.startswith(tail[-size:]):
                cand = len(norm) - size
                if cand < best:
                    best = cand
                break
    return min(best, len(text))


_RETRY_MAX = 1


def _mentions_tool(text, tool_names):
    if not tool_names or not text:
        return False
    for n in tool_names:
        if re.search(r"\b" + re.escape(n) + r"\b", text):
            return True
    return False


def _retry_feedback_text():
    ex = (
        f"{DSML_OPEN}\n"
        f'{DSML_TAG_PREFIX}invoke name="TOOL_NAME">\n'
        f'{DSML_TAG_PREFIX}parameter name="ARG_NAME" string="true">VALUE{DSML_CLOSE_PREFIX}parameter>\n'
        f'{DSML_CLOSE_PREFIX}invoke>\n'
        f"{DSML_CLOSE}"
    )
    return (
        "Your previous response contained a tool call whose markup was malformed "
        "and could not be parsed. Please re-issue the intended tool call using the "
        "standard DeepSeek DSML format exactly:\n" + ex + "\n"
        'One invoke per call, one parameter per argument; use string="true" for raw '
        'string values and string="false" for JSON values. Reply with only the tool call.'
    )


def _build_retry_payload(upstream_req, malformed_text):
    msgs = list(upstream_req.get("messages") or [])
    msgs.append({"role": "assistant", "content": (malformed_text or "")[:4000]})
    msgs.append({"role": "user", "content": _retry_feedback_text()})
    p = dict(upstream_req)
    p["messages"] = msgs
    return p


async def _open_upstream_stream(payload, headers):
    client = httpx.AsyncClient(timeout=HTTP_TIMEOUT)
    last_exc = None
    for attempt in range(3):
        try:
            resp = await client.send(
                client.build_request(
                    "POST", UPSTREAM + "/v1/chat/completions",
                    json=payload, headers=headers,
                ),
                stream=True,
            )
            return client, resp
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as e:
            last_exc = e
            log.warning("Upstream attempt %d failed: %s: %s", attempt + 1, type(e).__name__, e)
            if attempt < 2:
                await asyncio.sleep(1)
        except Exception as e:
            last_exc = e
            break
    await client.aclose()
    return None, last_exc


async def stream_with_sections(upstream_req, forwarded_for="", auth_header=None, user_agent=None):
    chunk_id = "chatcmpl-" + uuid.uuid4().hex[:12]
    model = upstream_req.get("model", "deepseek")
    # Only intercept/convert when tools are actually offered: without this
    # guard, tool-call markup merely *quoted* in ordinary content (e.g.
    # discussing this proxy) is mistaken for a real tool call.
    convert_tools = bool(upstream_req.get("tools"))
    tool_names = set()
    for t in (upstream_req.get("tools") or []):
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            n = t["function"].get("name")
            if isinstance(n, str) and n:
                tool_names.add(n)
    tool_names = tool_names or None

    req_headers = {"Accept": "text/event-stream"}
    # Forward client auth/UA — secured backends (e.g. DeepSeek API bridges)
    # return 403 if these are dropped.
    if auth_header:
        req_headers["Authorization"] = auth_header
    if user_agent:
        req_headers["User-Agent"] = user_agent
    if forwarded_for:
        req_headers["x-forwarded-for"] = forwarded_for

    client = httpx.AsyncClient(timeout=HTTP_TIMEOUT)
    resp = None
    last_exc = None
    for attempt in range(3):
        try:
            resp = await client.send(
                client.build_request(
                    "POST",
                    UPSTREAM + "/v1/chat/completions",
                    json=upstream_req,
                    headers=req_headers,
                ),
                stream=True,
            )
            break
        except (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError) as e:
            last_exc = e
            log.warning("Upstream attempt %d failed: %s: %s", attempt + 1, type(e).__name__, e)
            if attempt < 2:
                await asyncio.sleep(1)
        except Exception as e:
            last_exc = e
            break
    if resp is None:
        await client.aclose()
        err = f"{type(last_exc).__name__}: {last_exc}" if last_exc else "unknown"
        log.error("Failed to connect to upstream: %s", err)
        return JSONResponse(status_code=502, content={"error": {"message": f"Failed to connect to upstream: {err}", "type": "proxy_error"}})

    if resp.status_code != 200:
        err_content = await resp.aread()
        await resp.aclose()
        await client.aclose()
        log.error("Upstream returned error %d: %s", resp.status_code, err_content.decode("utf-8", errors="replace"))
        return Response(content=err_content, status_code=resp.status_code, media_type="application/json")

    async def generate(_client, _resp, _depth=0):
        nonlocal chunk_id, model
        buffer = ""
        segments = []   # (start, end, is_reasoning, field) spans of `buffer`
        held = []       # raw lines withheld (one-chunk holdback)
        dsml_mode = False
        emitted = 0        # chars of `buffer` already forwarded
        sent_finish = False  # a finish_reason chunk was actually forwarded

        def append_text(t, is_reason, field=None):
            nonlocal buffer
            start = len(buffer)
            buffer += t
            if segments and segments[-1][2] == is_reason and segments[-1][3] == field:
                s0, _, k0, f0 = segments[-1]
                segments[-1] = (s0, len(buffer), k0, f0)
            else:
                segments.append((start, len(buffer), is_reason, field))

        def emit_slice(a, b):
            out = []
            for (s, e, is_reason, field) in segments:
                lo, hi = max(a, s), min(b, e)
                if lo >= hi:
                    continue
                piece = buffer[lo:hi]
                if is_reason:
                    out.append(_make_delta_sse(chunk_id, model, {field or "reasoning": piece}))
                else:
                    out.append(_make_content_sse(chunk_id, model, piece))
            return out

        def reset_buffer():
            nonlocal buffer, emitted
            buffer = ""
            emitted = 0
            segments.clear()

        def flush_held():
            for h in held:
                yield h
            held.clear()

        try:
            async for raw_line in _resp.aiter_lines():
                if not raw_line:
                    continue

                ev = sse_json(raw_line)
                if ev is None:
                    yield raw_line + "\n\n"
                    continue
                if ev.get("done"):
                    continue

                if ev.get("id"):
                    chunk_id = ev["id"]
                if ev.get("model"):
                    model = ev["model"]

                if not convert_tools:
                    choices = ev.get("choices") or []
                    if choices and choices[0].get("finish_reason") is not None:
                        sent_finish = True
                    yield raw_line + "\n\n"
                    continue

                choices = ev.get("choices", [])
                if not choices:
                    # usage / metadata chunk
                    for h in flush_held():
                        yield h
                    yield raw_line + "\n\n"
                    continue

                delta = choices[0].get("delta", {})

                is_finish = choices[0].get("finish_reason") is not None

                if "role" in delta:
                    for h in flush_held():
                        yield h
                    if is_finish:
                        sent_finish = True
                    yield raw_line + "\n\n"
                    continue

                if delta.get("tool_calls"):
                    # Native structured tool call: release the safe prefix
                    # (dropping any incomplete marker fragment) and pass the
                    # chunk through unchanged.
                    if dsml_mode or held:
                        safe = _marker_candidate_start(buffer, tool_names)
                        if safe > emitted:
                            for part in emit_slice(emitted, safe):
                                yield part
                        reset_buffer()
                        dsml_mode = False
                    for h in flush_held():
                        yield h
                    if is_finish:
                        sent_finish = True
                    yield raw_line + "\n\n"
                    continue

                reasoning = delta.get("reasoning", "") or delta.get("reasoning_content", "")
                text = delta.get("content", "") or ""
                r_field = "reasoning" if delta.get("reasoning") else "reasoning_content"
                combined = reasoning + text

                if not combined:
                    for h in flush_held():
                        yield h
                    if not dsml_mode:
                        if is_finish:
                            sent_finish = True
                        yield raw_line + "\n\n"
                    continue

                if reasoning:
                    append_text(reasoning, True, r_field)
                if text:
                    append_text(text, False, None)

                if not dsml_mode and has_any_dsml_prefix(buffer, tool_names):
                    dsml_mode = True
                    safe = _marker_candidate_start(buffer, tool_names)
                    if safe > emitted:
                        for part in emit_slice(emitted, safe):
                            yield part
                        emitted = safe
                    held.clear()

                if dsml_mode:
                    if has_complete_raw_tool_block(buffer, tool_names):
                        idx = _find_open_marker_start(buffer, tool_names)
                        if idx > emitted:
                            for part in emit_slice(emitted, idx):
                                yield part
                        emitted = max(emitted, idx)
                        tcs = parse_raw_tool_calls(normalize_raw_tool_calls(buffer), tool_names)
                        if tcs:
                            for tc in build_stream_tool_call_chunks(tcs, chunk_id, model):
                                yield "data: " + json.dumps(tc) + "\n\n"
                            # Terminate with [DONE] — without it OpenCode treats
                            # the dropped stream as an error and retries forever.
                            yield "data: [DONE]\n\n"
                            return
                        # A complete-looking block that parses to nothing.
                        # If it mentions an offered tool, treat it as a
                        # malformed call and retry upstream with feedback.
                        if _depth < _RETRY_MAX and _mentions_tool(buffer, tool_names):
                            log.warning("malformed tool block; retrying upstream with feedback (attempt %d)", _depth + 1)
                            with contextlib.suppress(Exception):
                                await _resp.aclose()
                            with contextlib.suppress(Exception):
                                await _client.aclose()
                            new_client, new_resp = await _open_upstream_stream(
                                _build_retry_payload(upstream_req, buffer), req_headers)
                            if new_client is None:
                                err = f"{type(new_resp).__name__}: {new_resp}"
                                yield "data: " + json.dumps({"error": {"message": "retry failed: " + err}}) + "\n\n"
                                yield "data: [DONE]\n\n"
                                return
                            if new_resp.status_code != 200:
                                body = (await new_resp.aread()).decode("utf-8", errors="replace")
                                with contextlib.suppress(Exception):
                                    await new_resp.aclose()
                                with contextlib.suppress(Exception):
                                    await new_client.aclose()
                                yield "data: " + json.dumps({"error": {"message": body[:2000], "code": new_resp.status_code}}) + "\n\n"
                                yield "data: [DONE]\n\n"
                                return
                            async for out_chunk in generate(new_client, new_resp, _depth + 1):
                                yield out_chunk
                            return
                        # Otherwise: marker-shaped text that parses to nothing
                        # (markup quoted in prose). Flush it as content and
                        # keep streaming instead of cutting off.
                        log.warning("complete raw tool block parsed empty; falling back to content")
                        if emitted < len(buffer):
                            for part in emit_slice(emitted, len(buffer)):
                                yield part
                        reset_buffer()
                        dsml_mode = False
                    continue

                # Normal chunk: flush the previously held raw line(s), then
                # hold this one until the next chunk confirms it is safe.
                for h in flush_held():
                    yield h
                held.append(raw_line + "\n\n")
                emitted = len(buffer) - len(combined)

            # Stream ended
            if dsml_mode and emitted < len(buffer):
                # Block never "completed" (e.g. the model dropped the wrapper
                # close tag, as seen in real leaks). Try parsing what we have
                # before giving up: unwrapped invokes often parse fine.
                tcs = parse_raw_tool_calls(normalize_raw_tool_calls(buffer), tool_names, allow_unclosed=True)
                if tcs:
                    idx = _find_open_marker_start(buffer, tool_names)
                    if idx > emitted:
                        for part in emit_slice(emitted, idx):
                            yield part
                    for tc in build_stream_tool_call_chunks(tcs, chunk_id, model):
                        yield "data: " + json.dumps(tc) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
                if _depth < _RETRY_MAX and _mentions_tool(buffer, tool_names):
                    log.warning("unclosed tool block; retrying upstream with feedback (attempt %d)", _depth + 1)
                    with contextlib.suppress(Exception):
                        await _resp.aclose()
                    with contextlib.suppress(Exception):
                        await _client.aclose()
                    new_client, new_resp = await _open_upstream_stream(
                        _build_retry_payload(upstream_req, buffer), req_headers)
                    if new_client is None:
                        err = f"{type(new_resp).__name__}: {new_resp}"
                        yield "data: " + json.dumps({"error": {"message": "retry failed: " + err}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    if new_resp.status_code != 200:
                        body = (await new_resp.aread()).decode("utf-8", errors="replace")
                        with contextlib.suppress(Exception):
                            await new_resp.aclose()
                        with contextlib.suppress(Exception):
                            await new_client.aclose()
                        yield "data: " + json.dumps({"error": {"message": body[:2000], "code": new_resp.status_code}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    async for out_chunk in generate(new_client, new_resp, _depth + 1):
                        yield out_chunk
                    return
                # Marker seen but block never completed: drop only a trailing
                # incomplete marker fragment; keep all other text.
                if _ends_with_partial_marker(buffer):
                    safe = _marker_candidate_start(buffer, tool_names)
                else:
                    safe = len(buffer)
                if safe > emitted:
                    for part in emit_slice(emitted, safe):
                        yield part
                emitted = len(buffer)
            else:
                for h in flush_held():
                    yield h

            if not sent_finish:
                yield "data: " + json.dumps({
                    "id": chunk_id,
                    "object": "chat.completion.chunk",
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}],
                }) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            with contextlib.suppress(Exception):
                await _resp.aclose()
            with contextlib.suppress(Exception):
                await _client.aclose()

    return StreamingResponse(generate(client, resp), media_type="text/event-stream")


@app.api_route("/v1/chat/completions", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy(request: Request):
    body_bytes = await request.body()
    stream = False
    try:
        j = json.loads(body_bytes)
        if j:
            _sanitize_chat_internal_artifact_history(j)
            _sanitize_degenerate_repetition_history(j)
            _normalize_assistant_messages(j.get("messages"))
            _drop_empty_tools(j)
            _disable_responses_reasoning_merge(j)
        if j and "tools" in j and isinstance(j["tools"], list):
            j["tools"] = [t for t in j["tools"] if isinstance(t, dict) and t.get("type") == "function"]
            if not j["tools"]:
                j.pop("tools")
        stream = j.get("stream", False)
        log.info("REQUEST: model=%s stream=%s msgs=%d tools=%d",
                 j.get("model", "?"), stream,
                 len(j.get("messages", [])),
                 len(j.get("tools", [])) if j and "tools" in j else 0)
        for i, msg in enumerate(j.get("messages", [])):
            role = msg.get("role", "?")
            content = msg.get("content", "")
            tc = msg.get("tool_calls")
            log.info("  msg[%d] role=%s content_len=%d tool_calls=%s",
                     i, role, len(content or ""),
                     len(tc) if tc else 0)
    except Exception:
        j = None
        log.info("REQUEST (raw): %s", body_bytes.decode("utf-8", errors="replace")[:1000])

    client_host = request.client.host if request.client else "unknown"
    upstream_headers = strip_hop_by_hop_headers(dict(request.headers))
    upstream_headers.pop("host", None)
    upstream_headers["content-type"] = "application/json"
    if not upstream_headers.get("x-forwarded-for"):
        upstream_headers["x-forwarded-for"] = client_host

    if stream:
        if j is None:
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
                r = await client.post(
                    UPSTREAM + "/v1/chat/completions",
                    content=body_bytes,
                    headers=upstream_headers,
                )
            return Response(content=r.content, status_code=r.status_code, headers=upstream_response_headers(r))
        log.info("RESPONSE: streaming via stream_with_sections")
        return await stream_with_sections(
            j,
            client_host,
            auth_header=upstream_headers.get("authorization"),
            user_agent=upstream_headers.get("user-agent"),
        )

    ns_names = set()
    for t in ((j or {}).get("tools") or []):
        if isinstance(t, dict) and isinstance(t.get("function"), dict):
            n = t["function"].get("name")
            if isinstance(n, str) and n:
                ns_names.add(n)
    payload = j if j is not None else json.loads(body_bytes)

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        upstream_resp = await client.post(
            UPSTREAM + "/v1/chat/completions",
            json=payload,
            headers=upstream_headers,
        )

    try:
        result = upstream_resp.json()
        result = convert_non_streaming_response(
            result,
            convert=(j is None) or bool(j.get("tools")),
            tool_names=ns_names or None,
        )
        if _non_stream_malformed(result, ns_names or None):
            log.warning("non-stream malformed tool block; retrying with feedback")
            bad_content = (result.get("choices", [{}])[0].get("message", {}) or {}).get("content") or ""
            retry_payload = _build_retry_payload(payload, bad_content)
            async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
                upstream_resp = await client.post(
                    UPSTREAM + "/v1/chat/completions",
                    json=retry_payload,
                    headers=upstream_headers,
                )
            result = upstream_resp.json()
            result = convert_non_streaming_response(result, convert=True, tool_names=ns_names or None)
        msg = result.get("choices", [{}])[0].get("message", {})
        finish = result.get("choices", [{}])[0].get("finish_reason", "?")
        content_preview = (msg.get("content") or "")[:200].replace("\n", "\\n")
        if msg.get("tool_calls"):
            log.info("RESPONSE: non-stream tool_calls=%d finish=%s",
                     len(msg["tool_calls"]), finish)
        else:
            log.info("RESPONSE: non-stream finish=%s content=%s", finish, content_preview)
        return JSONResponse(content=result, status_code=upstream_resp.status_code)
    except Exception as e:
        log.info("RESPONSE: non-stream error=%s, raw_len=%d", e, len(upstream_resp.content))
        return Response(content=upstream_resp.content, status_code=upstream_resp.status_code, headers=upstream_response_headers(upstream_resp))


@app.get("/v1/models")
async def models_list(request: Request):
    headers = strip_hop_by_hop_headers(dict(request.headers))
    headers.pop("host", None)
    resp = await HTTP_CLIENT.get(UPSTREAM + "/v1/models", headers=headers)
    try:
        data = resp.json()
        log.info("MODELS: %d models returned", len(data.get("data", [])))
        return JSONResponse(content=data, status_code=resp.status_code)
    except (json.JSONDecodeError, ValueError):
        return Response(content=resp.content, status_code=resp.status_code, headers=upstream_response_headers(resp))





@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def catch_all_proxy(request: Request, path: str):
    body_bytes = await request.body()
    log.info("CATCH-ALL %s /%s body=%s", request.method, path,
             body_bytes.decode("utf-8", errors="replace")[:500])
    upstream_headers = strip_hop_by_hop_headers(dict(request.headers))
    upstream_headers.pop("host", None)
    client_host = request.client.host if request.client else "unknown"
    if not upstream_headers.get("x-forwarded-for"):
        upstream_headers["x-forwarded-for"] = client_host
    resp = await HTTP_CLIENT.request(
        request.method,
        UPSTREAM + "/" + path,
        headers=upstream_headers,
        content=body_bytes,
    )
    log.info("CATCH-ALL %s /%s -> %d (len=%d)", request.method, path,
             resp.status_code, len(resp.content))
    return Response(content=resp.content, status_code=resp.status_code, headers=upstream_response_headers(resp))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT)
