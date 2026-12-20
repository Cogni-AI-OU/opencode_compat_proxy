# DSML — DeepSeek tool-call markup

DSML is the XML-like tool-call format emitted by DeepSeek V4 models. Tags use the
fullwidth vertical bar `｜` (U+FF5C) as the namespace delimiter.

## Canonical syntax

```xml
<｜DSML｜tool_calls>
<｜DSML｜invoke name="function_name">
<｜DSML｜parameter name="location" string="true">San Francisco, CA</｜DSML｜parameter>
<｜DSML｜parameter name="count" string="false">5</｜DSML｜parameter>
</｜DSML｜invoke>
<｜DSML｜invoke name="other_function">
<｜DSML｜parameter name="flag" string="false">true</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜tool_calls>
```

- `<｜DSML｜tool_calls>…</｜DSML｜tool_calls>` wraps one or more invokes.
- `<｜DSML｜invoke name="…">` — the `name` attribute must be double-quoted.
- `<｜DSML｜parameter name="…" string="true|false">value</｜DSML｜parameter>`
  - `string="true"` → the value is a raw string.
  - `string="false"` → the value is JSON (number, boolean, array, object).
  - The `string` attribute is optional in practice; omitting it behaves like
    `string="true"` (raw string).
- Values are raw text (no XML entity decoding) and may span multiple lines.
- With thinking mode, reasoning is emitted inside `<think>…</think>` before the
  tool block.
- Whitespace/newlines between tags are insignificant.

## Variants seen in the wild

Models sometimes degrade the canonical form. Production parsers (vLLM) and
community reports list these variants:

| Variant | Example |
|---------|---------|
| ASCII pipe bars | `<|DSML|tool_calls>`, `<||DSML||tool_calls>` |
| Double fullwidth bars | `<｜｜DSML｜｜ calls>` |
| Alternate tag spellings | `toolcalls`, `tool`, `calls` instead of `tool_calls` |
| Space after bar prefix | `<｜DSML｜ invoke name="…">` |
| Missing leading bar | `<DSML｜ calls>` |
| Curly quotes in attributes | `name="…"` → `name=“…”` |
| Extra/misspelled attributes | `names="…"`, `string="…"` on the invoke tag |
| Compact / no newlines | tags adjacent with no whitespace |
| Block leaked into text | DSML emitted inside `content` or `reasoning` instead of structured `tool_calls` |
| Other envelopes | bare `<tool><parameter name="…">…</terminal>`; `<function_calls><invoke name="…">…` |
| Argument-named child tags | `<terminal><cd>/x</cd><command>ls</command></terminal>` (bare or inside `<tool_call>`) |

## How this proxy handles it

`proxy.py` normalizes and parses all of the shapes above:

- `_normalize_dsml_bars()` — curly quotes → straight, V4 bar/`calls` tag
  variants → canonical, whitespace between bar prefix and tag name collapsed.
- `normalize_raw_tool_calls()` — DSML pseudo-namespace and bare `<tool_calls>`
  blocks → canonical DSML.
- `parse_dsml_tool_calls()` — both `<name>/<parameters>` and
  `<｜DSML｜invoke>/<｜DSML｜parameter>` formats.
- `parse_qwen_xml_tool_calls()`, `parse_bare_xml_tool_calls()`,
  `parse_function_calls_invokes()`, `parse_named_args_tool_calls()` — fallback envelopes.
  The named-args form is only parsed when the tag name matches a tool offered in
  the request, to avoid matching HTML-like markup.
- Malformed-call retry: when a complete-looking block parses to nothing and
  mentions an offered tool name, the proxy retries the upstream request once
  with format feedback appended.
- Streaming: buffer + one-chunk holdback, marker detection across
  reasoning/content, tool-call output as chunked OpenAI `tool_calls`, reads
  only convert when the request offers `tools`.

## References

- DeepSeek-V4-Pro reference doc: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/raw/main/encoding/README.md
- DeepSeek-V4-Pro-0813 doc: https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/main/encoding/README.md
- Reference parser (`encoding_dsv4.py`): https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/encoding/encoding_dsv4.py
- HF discussion (degraded variants): https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/discussions/209
- vLLM encoding: https://github.com/vllm-project/vllm/blob/main/vllm/tokenizers/deepseek_v4_encoding.py
- vLLM parser: https://github.com/vllm-project/vllm/blob/main/vllm/parser/deepseek_v4.py
- Third-party write-up: https://github.com/can1357/oh-my-pi/blob/main/docs/toolconv/deepseek.md
