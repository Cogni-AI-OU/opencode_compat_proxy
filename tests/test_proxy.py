import asyncio
import json

import pytest

import proxy

BAR = chr(0xFF5C)
DQ = chr(34)
TOOLS = [{"type": "function"}]


def dsml_open():
    return "<" + BAR + "DSML" + BAR + "tool_calls>"


def dsml_close():
    return "</" + BAR + "DSML" + BAR + "tool_calls>"


def sse(obj):
    return "data: " + json.dumps(obj)


def content_line(text):
    return sse({"id": "c1", "model": "m",
                "choices": [{"delta": {"content": text}}]})


def reasoning_line(text):
    return sse({"id": "c1", "model": "m",
                "choices": [{"delta": {"reasoning": text}}]})


def finish_line(reason="stop"):
    return sse({"id": "c1", "model": "m",
                "choices": [{"delta": {}, "finish_reason": reason}]})


class FakeResp:
    def __init__(self, lines, status_code=200):
        self.lines = lines
        self.status_code = status_code
        self.closed = False

    async def aread(self):
        return b"\n".join(x.encode() for x in self.lines)

    async def aclose(self):
        self.closed = True

    def aiter_lines(self):
        async def gen():
            for line in self.lines:
                yield line
        return gen()


class FakeClient:
    def __init__(self, lines, status_code=200):
        self.resp = FakeResp(lines, status_code)
        self.request_json = None
        self.request_headers = None
        self.closed = False

    def build_request(self, method, url, json=None, headers=None):
        self.request_json = json
        self.request_headers = headers
        return None

    async def send(self, req, stream=False):
        return self.resp

    async def aclose(self):
        self.closed = True


def collect(monkeypatch, lines, req, status_code=200, **kwargs):
    fake = FakeClient(lines, status_code)
    monkeypatch.setattr(proxy.httpx, "AsyncClient", lambda **k: fake)

    async def go():
        resp = await proxy.stream_with_sections(req, **kwargs)
        if hasattr(resp, "body_iterator"):
            return "".join([c async for c in resp.body_iterator])
        return resp

    return asyncio.run(go()), fake


def events(text):
    out = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block.startswith("data:"):
            continue
        payload = block[len("data:"):].strip()
        out.append("[DONE]" if payload == "[DONE]" else json.loads(payload))
    return out


def content_text(evs):
    parts = []
    for ev in evs:
        if ev == "[DONE]" or not isinstance(ev, dict):
            continue
        for choice in ev.get("choices", []):
            delta = choice.get("delta", {}) or {}
            if delta.get("content"):
                parts.append(delta["content"])
    return "".join(parts)


def test_normalize_multiple_bare_tool_calls():
    text = (
        '<tool_calls><name>a</name><parameters>{}</parameters></tool_calls>'
        ' mid '
        '<tool_calls><name>b</name><parameters>{}</parameters></tool_calls>'
    )
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert [c['function']['name'] for c in tcs] == ['a', 'b']


def test_normalize_v4_variants():
    for tag in (
        '<' + BAR + BAR + 'DSML' + BAR + BAR + ' calls>',
        '<' + BAR + 'DSML' + BAR + ' calls>',
        '<||DSML|| calls>',
    ):
        body = tag + '<name>ls</name><parameters>{}</parameters>'
        close = tag.replace('<', '</', 1)
        tcs = proxy.parse_raw_tool_calls(
            proxy.normalize_raw_tool_calls(body + close)
        )
        assert [c['function']['name'] for c in tcs] == ['ls']


def test_normalize_curly_quotes_and_spaces():
    q1, q2 = chr(0x201C), chr(0x201D)
    raw = (
        '<' + BAR + 'DSML' + BAR + ' calls>\n'
        '<' + BAR + 'DSML' + BAR + ' invoke name=' + q1 + 'do_it' + q2 + '>\n'
        '<' + BAR + 'DSML' + BAR + ' parameter name=' + q1 + 'k' + q2
        + ' string=' + q1 + 'true' + q2 + '>v</' + BAR + 'DSML' + BAR
        + ' parameter>\n'
        '</' + BAR + 'DSML' + BAR + ' invoke>\n'
        '</' + BAR + 'DSML' + BAR + ' calls>'
    )
    assert proxy.has_complete_raw_tool_block(raw)
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(raw))
    assert [c['function']['name'] for c in tcs] == ['do_it']
    assert json.loads(tcs[0]['function']['arguments']) == {'k': 'v'}


def test_parse_dsml_name_parameters():
    text = (
        dsml_open() + '<name>ls</name>'
        '<parameters>{"path": "."}</parameters>' + dsml_close()
    )
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert len(tcs) == 1
    assert tcs[0]['function']['name'] == 'ls'
    assert json.loads(tcs[0]['function']['arguments']) == {'path': '.'}


def test_parse_dsml_invoke_parameter():
    p = '<' + BAR + 'DSML' + BAR
    text = (
        dsml_open()
        + p + 'invoke name="f">'
        + p + 'parameter name="k" string="true">v'
        + '</' + BAR + 'DSML' + BAR + 'parameter>'
        + '</' + BAR + 'DSML' + BAR + 'invoke>'
        + dsml_close()
    )
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert tcs[0]['function']['name'] == 'f'
    assert json.loads(tcs[0]['function']['arguments']) == {'k': 'v'}


def test_parse_dsml_invoke_extra_attributes():
    p = '<' + BAR + 'DSML' + BAR
    text = (
        dsml_open()
        + p + 'invoke name="f" string="true">'
        + p + 'parameter name="k" string="true">v'
        + '</' + BAR + 'DSML' + BAR + 'parameter>'
        + '</' + BAR + 'DSML' + BAR + 'invoke>'
        + dsml_close()
    )
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert tcs[0]['function']['name'] == 'f'
    assert json.loads(tcs[0]['function']['arguments']) == {'k': 'v'}


def test_parse_qwen_xml_and_json():
    xml = '<tool_call><name>q</name><parameters>{}</parameters></tool_call>'
    assert proxy.parse_qwen_xml_tool_calls(xml)[0]['function']['name'] == 'q'
    js = '<tool_call>{"name": "j", "arguments": {"a": 1}}</tool_call>'
    tcs = proxy.parse_qwen_xml_tool_calls(js)
    assert tcs[0]['function']['name'] == 'j'
    assert json.loads(tcs[0]['function']['arguments']) == {'a': 1}


def test_sse_json_variants():
    assert proxy.sse_json('data: {"a":1}') == {'a': 1}
    assert proxy.sse_json('data:{"a":1}') == {'a': 1}
    assert proxy.sse_json('data: [DONE]') == {'done': True}
    assert proxy.sse_json('event: ping') is None


def test_build_stream_tool_call_chunks_indices():
    tcs = [
        proxy.make_tool_call('a', '{}'),
        proxy.make_tool_call('b', '{}'),
    ]
    chunks = proxy.build_stream_tool_call_chunks(tcs, 'cid', 'm')
    idx = {
        c['choices'][0]['delta']['tool_calls'][0]['index']
        for c in chunks
        if 'tool_calls' in c['choices'][0]['delta']
    }
    assert idx == {0, 1}
    assert chunks[-1]['choices'][0]['finish_reason'] == 'tool_calls'


def test_convert_non_streaming_converts():
    body = {'choices': [{
        'message': {
            'content': dsml_open()
            + '<name>ls</name><parameters>{}</parameters>'
            + dsml_close()
        },
        'finish_reason': 'stop',
    }]}
    out = proxy.convert_non_streaming_response(body)
    msg = out['choices'][0]['message']
    assert msg['tool_calls'][0]['function']['name'] == 'ls'
    assert msg['content'] is None
    assert out['choices'][0]['finish_reason'] == 'tool_calls'


def test_convert_non_streaming_disabled():
    body = {'choices': [{
        'message': {
            'content': dsml_open()
            + '<name>ls</name><parameters>{}</parameters>'
            + dsml_close()
        },
        'finish_reason': 'stop',
    }]}
    out = proxy.convert_non_streaming_response(body, convert=False)
    msg = out['choices'][0]['message']
    assert 'tool_calls' not in msg
    assert out['choices'][0]['finish_reason'] == 'stop'


def test_strip_hop_by_hop_headers():
    h = proxy.strip_hop_by_hop_headers({
        'Content-Type': 'application/json',
        'Connection': 'keep-alive',
        'X-A': '1',
    })
    assert 'Content-Type' in h
    assert 'Connection' not in h
    assert h['X-A'] == '1'


def test_stream_no_tools_passthrough(monkeypatch):
    lines = [
        content_line('tag ' + dsml_open() + ' end'),
        finish_line(),
    ]
    out, fake = collect(monkeypatch, lines, {'model': 'm'})
    evs = events(out)
    assert content_text(evs) == 'tag ' + dsml_open() + ' end'
    assert evs[-1] == '[DONE]'
    finishes = [
        c['finish_reason'] for e in evs if isinstance(e, dict)
        for c in e.get('choices', [])
        if c.get('finish_reason')
    ]
    assert len(finishes) == 1


def test_stream_converts_dsml_block(monkeypatch):
    lines = [
        content_line('Working. '),
        content_line(dsml_open()),
        content_line('<name>ls</name><parameters>{}</parameters>'),
        content_line(dsml_close()),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert content_text(evs) == 'Working. '
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert evs[-1] == '[DONE]'


def test_stream_false_positive_keeps_streaming(monkeypatch):
    lines = [
        content_line('A ' + dsml_open() + ' junk ' + dsml_close()),
        content_line('more text'),
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert 'more text' in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_reasoning_passthrough(monkeypatch):
    lines = [
        reasoning_line('thinking hard'),
        content_line('answer'),
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('reasoning' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert content_text(evs) == 'answer'
    assert '<think' not in out


def test_stream_usage_chunk_forwarded(monkeypatch):
    usage = sse({'id': 'c1', 'model': 'm', 'choices': [],
                 'usage': {'total_tokens': 5}})
    lines = [content_line('x'), usage, finish_line()]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    assert 'usage' in out


def test_stream_forwards_auth_and_user_agent(monkeypatch):
    lines = [content_line('x'), finish_line()]
    out, fake = collect(
        monkeypatch, lines, {'model': 'm'},
        auth_header='Bearer tok', user_agent='ua/1',
    )
    assert fake.request_headers['Authorization'] == 'Bearer tok'
    assert fake.request_headers['User-Agent'] == 'ua/1'


def test_stream_non_200_returns_error(monkeypatch):
    lines = ['{"error": "boom"}']
    out, fake = collect(monkeypatch, lines, {'model': 'm'}, status_code=500)
    assert out.status_code == 500


def test_stream_partial_marker_still_finishes(monkeypatch):
    lines = [
        content_line('text <tool'),
        content_line('_calls> quoted'),
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert 'quoted' in content_text(evs)
    finishes = [
        c['finish_reason'] for e in evs if isinstance(e, dict)
        for c in e.get('choices', [])
        if c.get('finish_reason')
    ]
    assert len(finishes) == 1
    assert evs[-1] == '[DONE]'


def test_models_list_forwards_auth(monkeypatch):
    from types import SimpleNamespace

    class R:
        status_code = 200
        headers = {}
        content = b'{}'
        def json(self):
            return {'data': [{'id': 'm'}]}

    class C:
        headers = None
        async def get(self, url, headers=None):
            self.headers = headers
            return R()

    c = C()
    monkeypatch.setattr(proxy, 'HTTP_CLIENT', c)
    req = SimpleNamespace(headers={'Authorization': 'Bearer tok', 'Host': 'x'})
    resp = asyncio.run(proxy.models_list(req))
    assert resp.status_code == 200
    assert c.headers.get('Authorization') == 'Bearer tok'


def test_stream_dsml_in_reasoning_converts(monkeypatch):
    lines = [
        reasoning_line('thinking ' + dsml_open()),
        reasoning_line('<name>ls</name><parameters>{}</parameters>'),
        reasoning_line(dsml_close()),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    rtext = ''.join(
        (c.get('delta') or {}).get('reasoning', '') or (c.get('delta') or {}).get('reasoning_content', '')
        for e in evs if isinstance(e, dict)
        for c in e.get('choices', [])
    )
    assert 'thinking ' in rtext
    assert 'thinking ' not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_false_positive_keeps_reasoning_channel(monkeypatch):
    lines = [
        reasoning_line('secret thought ' + '<tool_call>'),
        content_line(' and </tool_call> tail text'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert 'secret thought' not in content_text(evs)
    rtext = ''.join(
        (c.get('delta') or {}).get('reasoning', '') or (c.get('delta') or {}).get('reasoning_content', '')
        for e in evs if isinstance(e, dict)
        for c in e.get('choices', [])
    )
    assert 'secret thought' in rtext
    assert 'tail text' in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_parse_bare_xml_tool_call():
    text = ('Prose before.\n<terminal>\n'
            '<parameter name="command">echo hi</parameter>\n'
            '<parameter name="cd">/tmp</parameter>\n'
            '</terminal>\nprose after.')
    assert proxy.has_complete_raw_tool_block(text)
    assert proxy.has_any_dsml_prefix(text)
    tcs = proxy.parse_raw_tool_calls(text)
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args == {'command': 'echo hi', 'cd': '/tmp'}


def test_stream_bare_xml_block_converts(monkeypatch):
    lines = [
        content_line('Now rewiring delta.\n'),
        content_line('<\n'),
        content_line('<terminal>\n'),
        content_line('<parameter name="command">echo x</parameter>\n'),
        content_line('<parameter name="cd">/tmp</parameter>\n'),
        content_line('</terminal>'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert '<terminal>' not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_native_tool_call_after_partial_marker(monkeypatch):
    native = sse({'id': 'x', 'model': 'm', 'choices': [{'delta': {
        'tool_calls': [{'index': 0, 'id': 'call_1', 'type': 'function',
                        'function': {'name': 'f', 'arguments': '{}'}}]}}]})
    lines = [
        reasoning_line('thinking ' + dsml_open()),
        native,
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    native_seen = any(
        (c.get('delta') or {}).get('tool_calls')
        for e in evs if isinstance(e, dict)
        for c in e.get('choices', [])
    )
    assert native_seen
    assert evs[-1] == '[DONE]'


def test_parse_function_calls_invoke():
    # Mirrors a real leaked block: <function_calls> wrapped invoke with
    # read-only command, written inside thinking as plain text
    text = (
        'I will run the check now.\n'
        '<function_calls>\n'
        '<invoke name="terminal">\n'
        '<parameter name="cd">/tmp/proj</parameter>\n'
        '<parameter name="command">gofmt -l .; go vet ./... && echo "vet ok" | tail -6</parameter>\n'
        '<parameter name="timeout_ms">240000</parameter>\n'
        '</invoke>\n'
        '</function_calls>'
    )
    assert proxy.has_complete_raw_tool_block(text)
    assert proxy.has_any_dsml_prefix(text)
    tcs = proxy.parse_raw_tool_calls(text)
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args['cd'] == '/tmp/proj'
    assert 'go vet' in args['command']
    assert args['timeout_ms'] == '240000'


def test_stream_function_calls_invoke(monkeypatch):
    lines = [
        reasoning_line('Let me run the tests now.'),
        reasoning_line('<function_calls>\n<invoke name="terminal">'),
        reasoning_line('<parameter name="command">ls -la; echo done</parameter>'),
        reasoning_line('<parameter name="cd">/tmp</parameter>'),
        reasoning_line('</invoke>\n</function_calls>'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert 'function_calls' not in content_text(evs)
    assert evs[-1] == '[DONE]'
    # Mirrors a real malformed call from the sigil thread (read-only command)
    text = (
        'Let me run bench-compare.\n\n<\n\n<terminal>\n'
        '<parameter name="command">cd /tmp/project && sed -n 205,270p AGENTS.md; ls -la</parameter>\n'
        '<parameter name="cd">/tmp/project</parameter>\n'
        '</terminal>'
    )
    assert proxy.has_complete_raw_tool_block(text)
    tcs = proxy.parse_raw_tool_calls(text)
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args['cd'] == '/tmp/project'
    assert 'sed -n' in args['command']


def test_parse_bare_terminal_readonly():
    text = (
        'Let me run bench-compare.\n\n<\n\n<terminal>\n'
        '<parameter name="command">cd /tmp/project && sed -n 205,270p AGENTS.md; ls -la</parameter>\n'
        '<parameter name="cd">/tmp/project</parameter>\n'
        '</terminal>'
    )
    assert proxy.has_complete_raw_tool_block(text)
    tcs = proxy.parse_raw_tool_calls(text)
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args['cd'] == '/tmp/project'
    assert 'sed -n' in args['command']


def test_stream_bare_terminal_readonly_with_garble(monkeypatch):
    # block, emitted inside thinking
    lines = [
        reasoning_line('Now rewiring delta.\n'),
        reasoning_line('<\n'),
        reasoning_line('<terminal>\n'),
        reasoning_line('<parameter name="command">ls -la; sed -n 1p AGENTS.md</parameter>\n'),
        reasoning_line('<parameter name="cd">/tmp/project</parameter>\n'),
        reasoning_line('</terminal>\n\n<\n'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    args = None
    for e in evs:
        if isinstance(e, dict):
            for c in e.get('choices', []):
                tcs = (c.get('delta') or {}).get('tool_calls') or []
                for tc in tcs:
                    a = tc.get('function', {}).get('arguments')
                    if a:
                        args = (args or '') + a
    assert args and 'ls -la' in args
    assert evs[-1] == '[DONE]'


def test_parse_bare_read_file_curly_quotes():
    # Same bare shape with curly-quote attributes (seen in V4-style leaks)
    q1, q2 = chr(0x201C), chr(0x201D)
    text = (
        'Let me check.\n'
        '<read_file>\n'
        '<parameter name=' + q1 + 'path' + q2 + '>' + '/tmp/a.txt' + '</parameter>\n'
        '</read_file>'
    )
    assert proxy.has_complete_raw_tool_block(text)
    tcs = proxy.parse_raw_tool_calls(text)
    assert tcs[0]['function']['name'] == 'read_file'
    assert json.loads(tcs[0]['function']['arguments']) == {'path': '/tmp/a.txt'}


def test_stream_bare_read_file_curly_quotes(monkeypatch):
    q1, q2 = chr(0x201C), chr(0x201D)
    lines = [
        reasoning_line('Let me find the mode names list.\n'),
        reasoning_line('<\n'),
        reasoning_line('<read_file>\n'),
        reasoning_line('<parameter name=' + q1 + 'path' + q2 + '>/tmp/a.txt</parameter>\n'),
        reasoning_line('</read_file>'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert evs[-1] == '[DONE]'


def test_stream_prefix_and_marker_same_chunk(monkeypatch):
    lines = [
        content_line('Working. ' + dsml_open()),
        content_line('<name>ls</name><parameters>{}</parameters>'),
        content_line(dsml_close()),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert content_text(evs) == 'Working. '
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))


def test_stream_whole_block_one_chunk(monkeypatch):
    block = (dsml_open() + '<name>ls</name><parameters>{}</parameters>'
             + dsml_close())
    lines = [content_line('Working. ' + block)]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert content_text(evs) == 'Working. '
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert evs[-1] == '[DONE]'


def test_has_complete_requires_open_before_close():
    close = dsml_close()
    open_ = dsml_open()
    assert not proxy.has_complete_raw_tool_block(close + ' prose ' + open_)
    assert proxy.has_complete_raw_tool_block(open_ + ' x ' + close)


def test_stream_stray_close_fragment_before_real_block(monkeypatch):
    close = dsml_close()
    open_ = dsml_open()
    p = '<' + BAR + 'DSML' + BAR
    lines = [
        reasoning_line('tag `' + close[:-1]),
        content_line('>` broken) prose before block'),
        content_line(' ' + open_),
        content_line(p + 'invoke name="f">'),
        content_line(p + 'parameter name="k" string="true">v'),
        content_line('</' + BAR + 'DSML' + BAR + 'parameter>'),
        content_line('</' + BAR + 'DSML' + BAR + 'invoke>'),
        content_line(close),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert 'prose before block' in content_text(evs)
    assert '<' + BAR + 'DSML' not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_retries_transient_connect_timeout(monkeypatch):
    calls = {'n': 0}

    class Flaky(FakeClient):
        async def send(self, req, stream=False):
            calls['n'] += 1
            if calls['n'] == 1:
                raise proxy.httpx.ConnectTimeout('')
            return self.resp

    async def nosleep(*a):
        pass
    monkeypatch.setattr(proxy.asyncio, 'sleep', nosleep)
    lines = [content_line('hi'), finish_line()]
    fake = Flaky(lines)
    monkeypatch.setattr(proxy.httpx, 'AsyncClient', lambda **k: fake)

    async def go():
        resp = await proxy.stream_with_sections({'model': 'm'})
        return ''.join([c async for c in resp.body_iterator])

    out = asyncio.run(go())
    assert calls['n'] == 2
    assert 'hi' in out
    assert out.rstrip().endswith('[DONE]')


def test_stream_connect_failure_returns_502_with_type(monkeypatch):
    class Dead(FakeClient):
        async def send(self, req, stream=False):
            raise proxy.httpx.ConnectTimeout('')

    async def nosleep(*a):
        pass
    monkeypatch.setattr(proxy.asyncio, 'sleep', nosleep)
    fake = Dead([])
    monkeypatch.setattr(proxy.httpx, 'AsyncClient', lambda **k: fake)
    resp = asyncio.run(proxy.stream_with_sections({'model': 'm'}))
    assert resp.status_code == 502
    assert b'ConnectTimeout' in resp.body


def test_strip_degenerate_repetition():
    bad = 'normal thinking' + ('<\n\n' * 30) + '</乱码>'
    cleaned = proxy._strip_degenerate_repetition(bad)
    assert cleaned == 'normal thinking'
    good = 'a < b and x < y, and <div>text</div>'
    assert proxy._strip_degenerate_repetition(good) == good


def test_sanitize_degenerate_repetition_history():
    payload = {'messages': [
        {'role': 'assistant', 'content': 'ok',
         'reasoning_content': 'thought' + ('<\n' * 40)},
        {'role': 'assistant',
         'content': [{'type': 'text', 'text': 'ans' + ('<\n\n' * 25)}]},
    ]}
    proxy._sanitize_degenerate_repetition_history(payload)
    assert payload['messages'][0]['reasoning_content'] == 'thought'
    assert payload['messages'][1]['content'][0]['text'] == 'ans'


def test_parse_dsml_missing_leading_bar():
    # Mirrors a real leaked block: the DSML open tag lost its leading bar
    # (<DSML| calls>) and was preceded by a stray '<terminal' fragment.
    text = (
        'Let me check.\n\n<\n\n<terminal\n\n'
        '<DSML' + BAR + ' calls>\n'
        '<' + BAR + 'DSML' + BAR + ' invoke name="terminal">\n'
        '<' + BAR + 'DSML' + BAR
        + ' parameter name="command" string="true">cd /tmp/project && grep -n -- -c docs/x.md | head -8'
        + '</' + BAR + 'DSML' + BAR + ' parameter>\n'
        '<' + BAR + 'DSML' + BAR + ' parameter name="cd">/tmp/project'
        + '</' + BAR + 'DSML' + BAR + ' parameter>\n'
        '</' + BAR + 'DSML' + BAR + ' invoke>\n'
        '</' + BAR + 'DSML' + BAR + ' calls>'
    )
    assert proxy.has_complete_raw_tool_block(text)
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args['cd'] == '/tmp/project'
    assert 'grep -n' in args['command']


def test_stream_dsml_missing_leading_bar(monkeypatch):
    lines = [
        content_line('Let me check.\n\n<\n\n<terminal\n\n<DSML' + BAR + ' calls>\n'),
        content_line('<' + BAR + 'DSML' + BAR + ' invoke name="terminal">\n'),
        content_line('<' + BAR + 'DSML' + BAR + ' parameter name="cd">/tmp/project'
                     + '</' + BAR + 'DSML' + BAR + ' parameter>\n'),
        content_line('</' + BAR + 'DSML' + BAR + ' invoke>\n'),
        content_line('</' + BAR + 'DSML' + BAR + ' calls>'),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert ('<' + BAR + 'DSML') not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_parse_dsml_invoke_attr_typo_names():
    # Real leaked block: invoke attr was misspelled `names=` by the model.
    text = (
        dsml_open() + '\n'
        + '<' + BAR + 'DSML' + BAR + ' invoke names="terminal">\n'
        + '<' + BAR + 'DSML' + BAR + ' parameter name="cd" string="true">cb'
        + '</' + BAR + 'DSML' + BAR + ' parameter>\n'
        + '</' + BAR + 'DSML' + BAR + ' invoke>\n'
        + dsml_close()
    )
    tcs = proxy.parse_raw_tool_calls(proxy.normalize_raw_tool_calls(text))
    assert tcs[0]['function']['name'] == 'terminal'
    assert json.loads(tcs[0]['function']['arguments']) == {'cd': 'cb'}


TOOLS_NAMED = [{'type': 'function', 'function': {'name': 'terminal'}}]


def test_parse_named_args_terminal():
    # Bare <terminal> with argument-named child elements (read-only command)
    text = (
        '<terminal>\n'
        '<cd>/tmp/project</cd>\n'
        '<command>make 2>&1 | tail -10 && echo done</command>\n'
        '<timeout_ms>300000</timeout_ms>\n'
        '</terminal>\n'
    )
    assert proxy.has_complete_raw_tool_block(text, {'terminal'})
    assert proxy.has_any_dsml_prefix(text, {'terminal'})
    tcs = proxy.parse_raw_tool_calls(text, {'terminal'})
    assert tcs[0]['function']['name'] == 'terminal'
    args = json.loads(tcs[0]['function']['arguments'])
    assert args == {'cd': '/tmp/project',
                    'command': 'make 2>&1 | tail -10 && echo done',
                    'timeout_ms': '300000'}
    # not parsed without the whitelist
    assert proxy.parse_raw_tool_calls(text) == []


def test_parse_named_args_in_tool_call_wrapper():
    text = ('<tool_call>\n<terminal>\n<cd>/tmp/project</cd>\n'
            '<command>ls -la</command>\n</terminal>\n</tool_call>')
    tcs = proxy.parse_raw_tool_calls(text, {'terminal'})
    assert tcs[0]['function']['name'] == 'terminal'
    assert json.loads(tcs[0]['function']['arguments']) == {
        'cd': '/tmp/project', 'command': 'ls -la'}


def test_stream_named_args_terminal(monkeypatch):
    lines = [
        content_line('<terminal>\n'),
        content_line('<cd>/tmp/project</cd>\n'),
        content_line('<command>make 2>&1 | tail -10</command>\n'),
        content_line('</terminal>'),
    ]
    req = {'model': 'm', 'tools': TOOLS_NAMED}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert '<terminal>' not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_retries_malformed_tool_call(monkeypatch):
    class SeqClient:
        def __init__(self, responses):
            self.responses = list(responses)
            self.sent_payloads = []
            self.request_headers = None

        def build_request(self, method, url, json=None, headers=None):
            self.sent_payloads.append(json)
            self.request_headers = headers
            return None

        async def send(self, req, stream=False):
            return self.responses.pop(0)

        async def aclose(self):
            pass

    malformed = dsml_open() + ' terminal --help ' + dsml_close()
    first = FakeResp([content_line('Intro. '), content_line(malformed)])
    second = FakeResp([
        content_line(dsml_open()
                     + '<name>terminal</name>'
                     + '<parameters>{"command": "ls"}</parameters>'
                     + dsml_close()),
    ])
    fake = SeqClient([first, second])
    monkeypatch.setattr(proxy.httpx, 'AsyncClient', lambda **k: fake)
    req = {
        'model': 'm',
        'tools': [{'type': 'function', 'function': {'name': 'terminal'}}],
        'messages': [{'role': 'user', 'content': 'hi'}],
    }

    async def go():
        r = await proxy.stream_with_sections(req)
        return ''.join([c async for c in r.body_iterator])

    out = asyncio.run(go())
    evs = events(out)
    assert len(fake.sent_payloads) == 2
    p2 = fake.sent_payloads[1]
    assert p2['messages'][-2]['role'] == 'assistant'
    assert 'terminal --help' in p2['messages'][-2]['content']
    assert p2['messages'][-1]['role'] == 'user'
    assert 'malformed' in p2['messages'][-1]['content']
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert evs[-1] == '[DONE]'


def test_stream_unclosed_function_calls_converts(monkeypatch):
    # Real leak: model emitted the function_calls wrapper + invoke + params
    # but never the closing wrapper tag before the stream ended.
    lines = [
        reasoning_line('I will call the terminal now.'),
        reasoning_line('<function_calls>'),
        reasoning_line('<invoke name="terminal">'),
        reasoning_line('<parameter name="cd">/tmp/project</parameter>'),
        reasoning_line('<parameter name="command">ls -la | tail -5</parameter>'),
        reasoning_line('</invoke>'),
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert '<invoke' not in content_text(evs)
    assert evs[-1] == '[DONE]'


def test_stream_unclosed_dsml_converts(monkeypatch):
    # Same but with the DSML wrapper missing its close tag
    lines = [
        reasoning_line('running ' + dsml_open()),
        reasoning_line('<' + BAR + 'DSML' + BAR + 'invoke name="terminal">'),
        reasoning_line('<' + BAR + 'DSML' + BAR + 'parameter name="command" string="true">ls; echo ok</'
                       + BAR + 'DSML' + BAR + 'parameter>'),
        reasoning_line('</' + BAR + 'DSML' + BAR + 'invoke>'),
        finish_line(),
    ]
    req = {'model': 'm', 'tools': TOOLS}
    out, fake = collect(monkeypatch, lines, req)
    evs = events(out)
    assert any('tool_calls' in (c.get('delta') or {})
               for e in evs if isinstance(e, dict)
               for c in e.get('choices', []))
    assert evs[-1] == '[DONE]'
