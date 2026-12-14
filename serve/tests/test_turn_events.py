"""A request's turn, the calculations (serve/turn_events.py): the stop cut, the live state, the done results, the
engine's figures settled over passes, and a finished request's shares and history entry."""
import unittest

from serve.frontend import Event
from serve.turn_events import (cancelled_result, cut_at_stops, done_result, history_entry, live_state, request_figures,
                               settled_last)
from serve.util.text import StopMatcher


class StopCutTest(unittest.TestCase):
    def test_no_stops_passes_the_events(self):
        evs = [Event("content", "a"), Event("reasoning", "b")]
        self.assertIs(cut_at_stops(None, evs), evs)

    def test_content_cut_at_the_stop(self):
        stops = StopMatcher(["END"])
        out = cut_at_stops(stops, [Event("content", "hello EN"), Event("content", "D more")])
        self.assertEqual([(e.kind, e.text) for e in out], [("content", "hello ")])
        self.assertEqual(stops.hit, "END")
        self.assertEqual(cut_at_stops(stops, [Event("content", "after")]), [])

    def test_a_held_tail_goes_out_before_a_tool_call(self):
        stops = StopMatcher(["END"])
        call = Event("tool_start", None)
        out = cut_at_stops(stops, [Event("content", "a E"), call])
        self.assertEqual([(e.kind, e.text) for e in out], [("content", "a "), ("content", "E"), ("tool_start", None)])


class LiveStateTest(unittest.TestCase):
    def test_states(self):
        self.assertEqual(live_state("reasoning", False, False), "thinking")
        self.assertEqual(live_state("between", True, False), "thinking")
        self.assertEqual(live_state("between", True, True), "answering")
        self.assertEqual(live_state("between", False, False), "answering")
        self.assertEqual(live_state("content", True, False), "answering")


class DoneTest(unittest.TestCase):
    def test_cancelled(self):
        self.assertEqual(cancelled_result(), {"finish": "cancel", "completion_tokens": 0, "reused": 0,
                                              "timings": None, "reasoning_tokens": 0})

    def test_done_with_and_without_a_stop(self):
        d = done_result("stop", 7, {"cache_n": 3}, 2, 40, "END")
        self.assertEqual(d, {"finish": "stop", "completion_tokens": 7, "reused": 3, "timings": {"cache_n": 3},
                             "reasoning_tokens": 2, "prompt_tokens": 40, "stop_sequence": "END"})
        self.assertNotIn("stop_sequence", done_result("length", 7, None, 0, 40, None))
        self.assertEqual(done_result("length", 7, None, 0, 40, None)["reused"], 0)


class SettledLastTest(unittest.TestCase):
    def test_passes_add_up(self):
        last = {"decode_ms": 50.0, "generated": 10, "reused": 100, "prompt_ms": 9.0}
        st = {"passes": 2, "decode_ms": 120.0, "decoded": 25}
        out = settled_last(last, st, 80, 30.0)
        self.assertEqual((out["decode_ms"], out["generated"], out["reused"], out["prompt_ms"]), (120.0, 25, 80, 30.0))
        self.assertEqual(last["decode_ms"], 50.0)                  # the engine's own figures stay as they were

    def test_one_pass_keeps_the_engines_figures(self):
        last = {"decode_ms": 50.0, "generated": 10, "reused": 100}
        self.assertEqual(settled_last(last, {"passes": 1, "decode_ms": 1.0, "decoded": 1}, None, None), last)
        self.assertEqual(settled_last(last, {}, 80, None)["reused"], 80)


class FiguresTest(unittest.TestCase):
    def test_shares_and_times(self):
        last = {"hits": 30, "lookups": 40, "offloaded": 10, "file_reads": 5}
        st = {"first_token": 12.5, "started": 10.0, "windows": 4, "window_tokens": 10}
        fig = request_figures(last, st)
        self.assertEqual(fig, {"hit_rate": 0.75, "pcie_share": 0.2, "ssd_share": 0.1, "ttft": 2.5, "draft_len": 2.5})

    def test_nothing_reported(self):
        self.assertEqual(request_figures({}, {}), {"hit_rate": None, "pcie_share": None, "ssd_share": None,
                                                   "ttft": None, "draft_len": None})

    def test_history_entry(self):
        last = {"reused": 3, "prompt_ms": 20.0, "generated": 50, "decode_ms": 2000.0, "drafts_offered": 8,
                "drafts_accepted": 6}
        fig = {"hit_rate": 0.5, "pcie_share": None, "ssd_share": None, "ttft": 1.234, "draft_len": 1.666}
        h = history_entry("r_0007", "/v1/messages", 1, 100.0, 103.26, "stop", 40, 50, last, fig)
        self.assertEqual(h["duration_s"], 3.3)
        self.assertEqual(h["decode_tok_s"], 25.0)
        self.assertEqual((h["ttft_s"], h["draft_len"]), (1.23, 1.67))
        self.assertEqual((h["id"], h["slot"], h["prompt_tokens"], h["output_tokens"]), ("r_0007", 1, 40, 50))
        self.assertIsNone(history_entry("r", None, None, 0.0, 0.0, "stop", 0, 0, last, fig)["decode_tok_s"])


if __name__ == "__main__":
    unittest.main()
