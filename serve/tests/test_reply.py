"""serve/reply.py: a reply's passes, without an engine."""
import unittest

from serve.models.qwen import Qwen
from serve.prompt import REPLY_KEY, PromptText
from serve.reply import WRAP_SOFT_MAX, ChatReply, Reply, Thinking
from serve.util.text import ByteTokenizer

TOK = ByteTokenizer()
END = TOK.encode("<|im_end|>", parse_special=True)[0]
CLOSE = "</think>\n\n"


def feed(reply, text, answer_now=False):
    """The text's tokens as the engine's; the items, and whether the pass ended with one of them."""
    items = []
    for t in TOK.encode(text, parse_special=True):
        got = reply.take(t)
        if got is None:
            return items, True
        items += got
        if reply.decide(answer_now):
            return items, True
    return items, False


def chat(max_new=100, force=None, can_soften=False, sampling=None, **thinking):
    held = Thinking(**{"on": True, "close": CLOSE, "wrap_up": "Time is up." + CLOSE, **thinking})
    reply = ChatReply(TOK, {END}, sampling or {}, max_new, Qwen().parser(held.on, None), held, force)
    reply.loaded(TOK.encode("hi"), 4096, can_soften)
    return reply


def text(items, kind):
    return "".join(ev.text or "" for k, ev in items if k == "event" and ev.kind == kind)


class Raw(unittest.TestCase):
    def reply(self, stop, max_new=50):
        r = Reply(TOK, {END}, {"stop": stop}, max_new)
        r.loaded(TOK.encode("hi"), 4096, False)
        r.begin_pass()
        return r

    def test_a_tail_that_was_no_stop_string_goes_out(self):
        r = self.reply("STOP")
        items, over = feed(r, "one ST")
        self.assertFalse(over)
        self.assertEqual("".join(x for _, x in items), "one ")
        self.assertIsNone(r.next_pass(True, False))
        self.assertEqual(r.finish(), [("piece", "ST")])
        self.assertEqual(r.result(None)["finish"], "length")

    def test_a_stop_string_ends_it(self):
        r = self.reply("STOP")
        items, over = feed(r, "one STOP two")
        self.assertTrue(over)
        self.assertEqual("".join(x for _, x in items), "one ")
        self.assertEqual(r.finish(), [])
        done = r.result(None)
        self.assertEqual((done["finish"], done["stop_sequence"]), ("stop", "STOP"))

    def test_the_end_token_is_not_counted(self):
        r = self.reply([])
        feed(r, "ab<|im_end|>")
        self.assertEqual((r.n, r.finish_reason), (2, "stop"))


class Passes(unittest.TestCase):
    def test_the_budget_caps_the_pass_and_the_next_one_goes_on(self):
        r = chat(budget=5)
        self.assertEqual(r.begin_pass(), 5)
        _, over = feed(r, "think")
        self.assertFalse(over)                              # the engine ends the pass by itself
        extra = r.next_pass(True, False)
        self.assertEqual(TOK.decode(extra), "Time is up." + CLOSE)
        self.assertIn("budget reached (5 tokens)", r.note)
        for t in extra:
            r.write(t)
        self.assertTrue(r.go_on())
        self.assertEqual(TOK.decode(r.prompt), "hithinkTime is up." + CLOSE)
        self.assertEqual(r.sampling[REPLY_KEY], 2)
        self.assertEqual(r.begin_pass(), 100 - r.n)         # no budget any more
        items, over = feed(r, "yes<|im_end|>")
        self.assertTrue(over)
        self.assertIsNone(r.next_pass(False, False))
        self.assertEqual(text(items + r.finish(), "content"), "yes")
        self.assertEqual(r.finish_reason, "stop")

    def test_the_wrap_up_does_not_cost_the_answer(self):
        r = chat(max_new=5 + len(CLOSE) + 1, budget=5)
        r.begin_pass()
        feed(r, "think")
        self.assertEqual(TOK.decode(r.next_pass(True, False)), CLOSE)
        r = chat(max_new=5 + len(CLOSE), budget=5)          # nor is there one without room
        r.begin_pass()
        feed(r, "think")
        self.assertIsNone(r.next_pass(True, False))
        self.assertEqual(r.finish_reason, "length")

    def test_answer_now(self):
        r = chat()
        r.begin_pass()
        _, over = feed(r, "t", answer_now=True)
        self.assertTrue(over)
        self.assertEqual(TOK.decode(r.next_pass(False, False)), CLOSE)
        r = chat(can_soften=True)                           # the engine stops at its own pace
        r.begin_pass()
        _, over = feed(r, "t", answer_now=True)
        self.assertFalse(over)
        self.assertTrue(r.soften)
        feed(r, "hi")
        self.assertEqual(TOK.decode(r.next_pass(True, False)), CLOSE)
        self.assertIn("after 3 tokens", r.note)

    def test_a_turn_that_ends_inside_the_thinking_is_closed_once(self):
        r = chat(force="<tool_call>\n")
        r.begin_pass()
        _, over = feed(r, "t<|im_end|>")
        self.assertTrue(over)
        extra = r.next_pass(False, False)
        self.assertEqual(TOK.decode(extra), CLOSE + "<tool_call>\n")
        for t in extra:
            r.write(t)
        r.go_on()
        r.begin_pass()
        self.assertIsNone(r.force)

    def test_a_repeated_token_ends_the_thinking(self):
        r = chat(loop_tokens=4)
        r.begin_pass()
        items, over = feed(r, "abaaaaaa")
        self.assertTrue(over)
        self.assertEqual(text(items, "reasoning"), "abaaaa")
        self.assertIn("repeated one token 4 times", r.note or (r.next_pass(False, False) and r.note))

    def test_a_budget_the_engine_goes_past(self):
        thinking = dict(budget=None, answer_budget=lambda most, budget: 200)
        r = chat(max_new=1000, can_soften=True, **thinking)
        self.assertEqual(r.begin_pass(), 200)
        r.capped = False                                    # a pass that began before its thinking did
        items, over = feed(r, "x y " * 100)
        self.assertTrue(over and r.soften)
        self.assertEqual(r.n, 200 + WRAP_SOFT_MAX)

    def test_a_cancelled_reply_goes_no_further(self):
        r = chat(budget=2)
        r.begin_pass()
        feed(r, "ab")
        self.assertIsNone(r.next_pass(True, True))


class Counted(unittest.TestCase):
    def test_the_engine_counts_a_text_prompt_and_cuts_the_reply(self):
        prompt = PromptText(TOK, "hello", clip=True)
        r = ChatReply(TOK, {END}, {}, 1000, Qwen().parser(False, None), Thinking(False, close=CLOSE))
        r.loaded(prompt, 100, False)
        self.assertEqual(r.begin_pass(), 1000)
        r.settle(100)                                       # not counted yet
        self.assertEqual(r.max_new, 1000)
        prompt.set_counted(40, 52)
        r.settle(100)
        self.assertEqual((r.max_new, r.cap), (52, 52))

    def test_a_prompt_with_too_long_a_reply_is_refused(self):
        prompt = PromptText(TOK, "hello")
        r = ChatReply(TOK, {END}, {}, 80, Qwen().parser(True, None), Thinking(True, 10, close=CLOSE))
        r.loaded(prompt, 100, False)
        r.begin_pass()
        prompt.set_counted(40, 10)                          # the engine checked the budget's cap only
        with self.assertRaisesRegex(ValueError, "exceeds the context"):
            r.settle(100)


if __name__ == "__main__":
    unittest.main()
