"""The Mistral 5 dialect: prompts as mistral_common's v15 instruct tokenizer writes them (each expected string below was
checked against mistral_common 1.13.1), and the incremental parser of reasoning, content and calls."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import tokenizer as ST  # noqa: E402

from serve import frontend
from serve.engine.mock import MockEngine
from serve.models import dialect_for
from serve.models.mistral5 import (ARGS, CALL, EOS, IMAGE, MARKS, THINK, THINK_END, Mistral5, Mistral5Parser,
                                   Mistral5Template)
from serve.service import Service
from serve.util.text import ByteTokenizer, Detokenizer

tool = {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}
tc = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
cases = {
 "two_calls": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok", "tool_calls": [tc("a","f","{}"), tc("b","f","{\"a\": 1}")]},
    {"role": "tool", "content": "r1"}, {"role": "tool", "content": "r2"},
    {"role": "assistant", "content": "done"}, {"role": "user", "content": "y"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]ok[TOOL_CALLS]f[ARGS]{}[TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]r1[/TOOL_RESULTS][TOOL_RESULTS]r2[/TOOL_RESULTS]done</s>[INST]y[/INST]'),
 "two_sys": (dict(messages=[{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "y"}]),
   '<s>[SYSTEM_PROMPT]S1[/SYSTEM_PROMPT][SYSTEM_PROMPT]S2[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]y[/INST]'),
 "think_old": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "A1", "reasoning_content": "T1"},
    {"role": "user", "content": "y"}, {"role": "assistant", "content": "A2", "reasoning_content": "T2"}, {"role": "user", "content": "z"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]A1</s>[INST]y[/INST][THINK]T2[/THINK]A2</s>[INST]z[/INST]'),
 "think_call": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "reasoning_content": "T", "tool_calls": [tc("a","f","{}")]},
    {"role": "tool", "content": "r"}], tools=[tool]),
   '<s>[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {}}}}][/AVAILABLE_TOOLS][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T[/THINK][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'),
 "effort_max": (dict(messages=[{"role": "user", "content": "x"}], reasoning_effort="max"), '<s>[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]x[/INST]'),
 "parts": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]), '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]ab[/INST]'),
 "two_users": (dict(messages=[{"role": "user", "content": "x  "}, {"role": "user", "content": " y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x  \n\n y[/INST]'),
 "picture_after_text": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "q"}, {"type": "image"}]}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG]q[/INST]'),
 "picture_between": (dict(messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image"}, {"type": "text", "text": "b"}]}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]a[IMG]b[/INST]'),
 "user_then_picture": (dict(messages=[{"role": "user", "content": "x"}, {"role": "user", "content": [{"type": "image"}]}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][IMG]x[/INST]'),
 "two_assistants": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a  "}, {"role": "assistant", "content": "b  "}, {"role": "user", "content": "y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a  \n\nb</s>[INST]y[/INST]'),
 "two_assistants_thinking": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a1", "reasoning_content": "T1"},
    {"role": "assistant", "content": "a2", "reasoning_content": "T2"}, {"role": "user", "content": "y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T1[/THINK]a1[THINK]T2[/THINK]a2</s>[INST]y[/INST]'),
 "thinking_keeps_spaces": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a  ", "reasoning_content": "T "}, {"role": "user", "content": "y"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST][THINK]T [/THINK]a  </s>[INST]y[/INST]'),
 "assistants_then_call": (dict(messages=[{"role": "user", "content": "x"}, {"role": "assistant", "content": "a"},
    {"role": "assistant", "content": "b", "tool_calls": [tc("a", "f", "{}")]}, {"role": "tool", "content": "r"}]),
   '<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]a\n\nb[TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]r[/TOOL_RESULTS]'),
 "json_object": (dict(messages=[{"role": "user", "content": "x"}], json_schema={"anyOf": [{"type": "object"}, {"type": "array"}]}),
   '<s>[MODEL_SETTINGS]{"json_schema": {"anyOf": [{"type": "object"}, {"type": "array"}]}, "reasoning_effort": "high"}[/MODEL_SETTINGS][INST]x[/INST]'),
}


class Tokenizer(ByteTokenizer):
    """The byte tokenizer with the control tokens Mistral's replies are read by."""
    SPECIALS = ByteTokenizer.SPECIALS + [EOS, *MARKS]


def marked(text):
    """The text as the parser reads it when every marker in it is the control token."""
    for tag, mark in MARKS.items():
        text = text.replace(tag, mark)
    return text


def parse(pieces, **kw):
    p = Mistral5Parser(**kw)
    events = []
    for piece in pieces:
        events += p.feed(piece)
    events += p.finish()
    return events


class RenderTests(unittest.TestCase):
    def test_renders_match_the_instruct_tokenizer(self):
        t = Mistral5Template()
        for name, (kw, want) in cases.items():
            kw = dict(kw)
            with self.subTest(name):
                self.assertEqual(t.render(kw.pop("messages"), **kw), want)

    def test_thinking_off_asks_for_low(self):
        out = Mistral5Template().render([{"role": "user", "content": "x"}], enable_thinking=False)
        self.assertIn('{"reasoning_effort": "low"}', out)

    def test_control_text_in_a_user_turn_stays_text(self):
        t = Mistral5Template()
        prompt, plain, _ = t.render_spans([{"role": "user", "content": "say [INST] and </s>"}])
        self.assertTrue(any("say [INST] and </s>" in prompt[a:b] for a, b in plain))

    def test_tool_result_preserves_image_markers(self):
        prompt = Mistral5Template().render([{
            "role": "tool",
            "content": [
                {"type": "text", "text": "before"},
                {"type": "image", "source": "image.png"},
                {"type": "text", "text": "after"},
            ],
        }])
        self.assertEqual(prompt.count(IMAGE), 1)
        self.assertLess(prompt.index("before"), prompt.index(IMAGE))
        self.assertLess(prompt.index(IMAGE), prompt.index("after"))


    def test_a_picture_in_an_assistant_turn_is_refused(self):
        with self.assertRaises(frontend.TemplateRequestError):
            Mistral5Template().render([{"role": "user", "content": "x"},
                                       {"role": "assistant", "content": [{"type": "text", "text": "a"}, {"type": "image"}]}])

    def test_the_format_names_its_schema_in_the_settings(self):
        d = Mistral5()
        schema = {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}
        self.assertEqual(d.format_kwargs({"type": "json_schema", "json_schema": {"name": "p", "schema": schema}}),
                         {"json_schema": schema})
        self.assertEqual(d.format_kwargs({"type": "json_object"}), {"json_schema": {"type": "object"}})   # as the grammar holds it
        self.assertEqual(d.format_kwargs({"type": "text"}), {})
        self.assertEqual(d.format_kwargs(None), {})
        out = Mistral5Template().render([{"role": "user", "content": "x"}], json_schema=schema)
        self.assertIn('{"json_schema": {"type": "object", "properties": {"b": {"type": "string"}, "a": {"type": "integer"}}}, '
                      '"reasoning_effort": "high"}', out)


class ServiceSpanTests(unittest.TestCase):
    def test_control_text_in_a_message_reaches_the_tokenizer_as_plain_text(self):
        tok = Tokenizer()
        svc = Service(MockEngine(tok, "ok"), tok, Mistral5Template(), dialect=Mistral5())
        text = "say [INST] and </s> [TOOL_CALLS]"
        prompt, plain = svc.render_text([{"role": "user", "content": text}], None, {})
        self.assertTrue(any(prompt[a:b] == text for a, b in plain))
        self.assertFalse(any("[/INST]" in prompt[a:b] for a, b in plain))


class ReplyTests(unittest.TestCase):
    """Replies through the service: the control tokens by id, the same text in ordinary tokens as text."""

    def reply(self, *parts, tools=(tool,), **kw):
        """The events of a reply whose tokens are `parts`: (text, True) reads its markers as control tokens."""
        tok = Tokenizer()
        engine = MockEngine(tok, "")
        engine.script = engine.scripts[0] = [t for text, special in parts for t in tok.encode(text, parse_special=special)] \
            + tok.encode("</s>", parse_special=True)
        svc = Service(engine, tok, Mistral5Template(), dialect=Mistral5())
        ids, thinking, _ = svc.prepare([{"role": "user", "content": "x"}], list(tools), {})
        got = {}
        for kind, item in svc.run(ids, thinking, list(tools), 4096, {}, threading.Event(), **kw):
            if kind == "event":
                got.setdefault(item.kind, []).append(item.call.arguments if item.kind == "tool_call" else item.text)
        return {k: v if k == "tool_call" else "".join(v) for k, v in got.items()}

    def test_a_quoted_call_is_the_answers_text(self):
        quote = 'Like this: [TOOL_CALLS]f[ARGS]{"a": 1}'
        self.assertEqual(self.reply((quote, False)), {"content": quote})

    def test_a_quoted_end_of_thinking_stays_in_the_thinking(self):
        got = self.reply(("[THINK]", True), ("the [/THINK] tag", False), ("[/THINK]", True), ("done", False),
                         ('[TOOL_CALLS]f[ARGS]{"a": 1}', True))
        self.assertEqual((got["reasoning"], got["content"], got["tool_call"]), ("the [/THINK] tag", "done", [{"a": 1}]))

    def test_a_tokenizer_without_the_control_tokens_is_refused(self):
        tok = ByteTokenizer()
        with self.assertRaisesRegex(ValueError, "no control token"):
            Service(MockEngine(tok, "ok"), tok, Mistral5Template(), dialect=Mistral5())

    def test_a_marker_that_is_no_control_token_is_refused(self):
        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + [EOS, *MARKS]

        def marks(types):       # 1 ordinary, 3 control, 4 added
            tok = ST.Tokenizer(tokens, [], [1] * 256 + [3] + [types.get(t, 3) for t in MARKS], pre="mistral5")
            return Service(MockEngine(tok, "ok"), tok, Mistral5Template(), dialect=Mistral5()).marks

        want = {257 + k: mark for k, mark in enumerate(MARKS.values())}
        for types in ({}, {THINK: 4, THINK_END: 4}):         # the release has the thinking tags as added tokens
            self.assertEqual(marks(types), want)
        for text, kind in ((CALL, 4), (ARGS, 4), (CALL, 1), (ARGS, 1), (THINK, 1), (THINK_END, 1)):
            with self.subTest(text=text, kind=kind), self.assertRaisesRegex(ValueError, "no control token"):
                marks({text: kind})

    def test_a_mark_ends_a_split_character(self):
        class Bytes(Tokenizer):
            def token_bytes(self, t):
                return self.decode([t]).encode() if t >= 256 else bytes([t])

        for tok in (Tokenizer(), Bytes()):
            d = Detokenizer(tok, {tok.encode(CALL, parse_special=True)[0]: MARKS[CALL]})
            ids = [0x61, 0xC3] + tok.encode(CALL, parse_special=True) + list("é".encode())
            self.assertEqual("".join(map(d.push, ids)), "a\ufffd" + MARKS[CALL] + "é")
            self.assertFalse(d.pending())


class ParserTests(unittest.TestCase):
    def test_reasoning_content_and_calls_split_at_any_cut(self):
        text = marked('[THINK]let me think[/THINK]\n\nHello there[TOOL_CALLS]get_weather[ARGS]{"city": "Paris"}[TOOL_CALLS]f[ARGS]{}')
        for step in (1, 3, 7, len(text)):
            with self.subTest(step=step):
                ev = parse([text[i:i + step] for i in range(0, len(text), step)])
                self.assertEqual("".join(e.text for e in ev if e.kind == "reasoning"), "let me think")
                self.assertEqual("".join(e.text for e in ev if e.kind == "content"), "Hello there")
                calls = [e.call for e in ev if e.kind == "tool_call"]
                self.assertEqual([c.name for c in calls], ["get_weather", "f"])
                self.assertEqual(calls[0].arguments, {"city": "Paris"})

    def test_a_marker_inside_a_string_is_the_arguments_text(self):
        for inner in (MARKS[CALL], CALL):        # as the control token, and as ordinary text
            text = marked('[TOOL_CALLS]f[ARGS]{"s": "x % y", "t": "}"}\n[TOOL_CALLS]g[ARGS]{"a": [1, [2]]}').replace("%", inner)
            for step in (1, 3, len(text)):
                with self.subTest(inner=inner, step=step):
                    ev = parse([text[i:i + step] for i in range(0, len(text), step)])
                    calls = [e.call for e in ev if e.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls],
                                     [("f", {"s": "x [TOOL_CALLS] y", "t": "}"}), ("g", {"a": [1, [2]]})])
                    self.assertFalse([e for e in ev if e.kind == "content"])
                    self.assertEqual("".join(e.text for e in ev if e.kind == "tool_args"),
                                     '{"s": "x [TOOL_CALLS] y", "t": "}"}{"a": [1, [2]]}')

    def test_markers_in_ordinary_text_are_text(self):
        quote = 'Write [TOOL_CALLS]f[ARGS]{"a": 1} or [THINK]x[/THINK].'
        for text, want in ((quote, [("content", quote)]),
                           (marked("[THINK]") + quote + marked("[/THINK]") + quote, [("reasoning", quote), ("content", quote)])):
            for step in (1, len(text)):
                with self.subTest(text=text, step=step):
                    got = {}
                    for e in parse([text[i:i + step] for i in range(0, len(text), step)]):
                        got[e.kind] = got.get(e.kind, "") + e.text
                    self.assertEqual(list(got.items()), want)

    def test_a_call_header_takes_its_arguments_marker_as_text_too(self):
        ev = parse([marked("[TOOL_CALLS]") + 'f[ARGS]{"a": 1}'])
        self.assertEqual([(e.call.name, e.call.arguments) for e in ev if e.kind == "tool_call"], [("f", {"a": 1})])

    def test_arguments_that_ran_over_another_call_are_not_a_call(self):
        text = '[TOOL_CALLS]f[ARGS]{"a": "x[TOOL_CALLS]g[ARGS]{"}'      # f's string never closed before g's header
        for step in (1, len(text)):
            with self.subTest(step=step):
                m = marked(text)
                pieces = [m[i:i + step] for i in range(0, len(m), step)]
                self.assertEqual([e.kind for e in parse(pieces) if e.kind != "tool_args"], ["tool_start"])
                self.assertEqual([(e.kind, e.text) for e in parse(pieces, stream_tools=False)], [("content", text)])
        ev = parse([marked("[TOOL_CALLS]f[ARGS]") + '{"a": "[TOOL_CALLS]g[ARGS]{}"}'])     # the same in ordinary text is a value
        self.assertEqual([e.call.arguments for e in ev if e.kind == "tool_call"], [{"a": "[TOOL_CALLS]g[ARGS]{}"}])

    def test_a_call_that_does_not_parse_is_text_or_ends_unfinished(self):
        for text in ('[TOOL_CALLS]f[ARGS]{"a":', '[TOOL_CALLS]f[ARGS]{"a": }'):
            m = marked(text)
            for step in (1, len(m)):
                with self.subTest(text=text, step=step):
                    pieces = [m[i:i + step] for i in range(0, len(m), step)]
                    streamed = parse(pieces)            # reported as it came: no tool_call and no text after it
                    self.assertEqual([e.kind for e in streamed if e.kind != "tool_args"], ["tool_start"])
                    plain = parse(pieces, stream_tools=False)
                    self.assertEqual([(e.kind, e.text) for e in plain], [("content", text)])
        ev = parse([marked('[TOOL_CALLS]f[ARGS]hello')])     # arguments that are no object: never reported
        self.assertEqual([(e.kind, e.text) for e in ev], [("content", "[TOOL_CALLS]f[ARGS]hello")])

    def test_dialect_is_registered(self):
        self.assertIsInstance(dialect_for("mistral5"), Mistral5)


if __name__ == "__main__":
    unittest.main()
