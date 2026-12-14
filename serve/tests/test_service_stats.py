"""The stats a Service shows, the calculations (serve/service_stats.py): the windowed rate, slot counts, the state
name, the best requests and the machine block."""
import unittest

from serve.service_stats import (BEST_MAX_READ_TOK_S, BEST_MIN_OUT, BEST_MIN_READ, activity, best_after,
                                 machine_view, rate_of, slot_counts)


class RateTest(unittest.TestCase):
    def test_idle_and_before_the_first_token(self):
        self.assertEqual(rate_of({"busy": False}, [], 10.0), 0.0)
        self.assertEqual(rate_of({"busy": True, "first_token": None}, [], 10.0), 0.0)

    def test_the_window(self):
        rate = [(7.5, 0), (9.0, 50), (10.0, 150)]       # the first sample is past the 2 s window
        self.assertEqual(rate_of({"busy": True, "first_token": 7.0, "generated": 150}, rate, 10.0), 100.0)

    def test_the_mean_before_the_window_spans(self):
        s = {"busy": True, "first_token": 9.9, "generated": 10}
        self.assertEqual(rate_of(s, [(10.0, 10)], 10.0), 40.0)   # the span floored at 0.25 s


class SlotsTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(slot_counts(0, 1, 2, 0), {"total": 1, "active": 1, "queue_depth": 2})
        self.assertEqual(slot_counts(4, 6, 1, 3), {"total": 4, "active": 3, "queue_depth": 4})
        self.assertEqual(slot_counts(4, 1, 0, 3)["active"], 0)


class ActivityTest(unittest.TestCase):
    def test_states(self):
        self.assertEqual(activity(True, True, True, False, True, False), "loading")
        self.assertEqual(activity(False, True, True, False, True, False), "reading")
        self.assertEqual(activity(False, True, True, True, True, False), "generating")
        self.assertEqual(activity(False, True, False, False, True, False), "generating")
        self.assertEqual(activity(False, False, False, False, False, True), "unloaded")
        self.assertEqual(activity(False, False, False, False, True, True), "asleep")
        self.assertEqual(activity(False, False, False, False, True, False), "idle")


class BestTest(unittest.TestCase):
    def entry(self, **kw):
        r = {"id": "r_0001", "time": 1.0, "output_tokens": BEST_MIN_OUT, "decode_tok_s": 50.0, "prompt_tokens": 0,
             "reused": 0, "prompt_ms": None}
        r.update(kw)
        return r

    def test_decode_record(self):
        best = best_after({}, self.entry())
        self.assertEqual(best["decode"]["tok_s"], 50.0)
        self.assertEqual(best_after(best, self.entry(decode_tok_s=40.0)), best)
        self.assertEqual(best_after({}, self.entry(output_tokens=BEST_MIN_OUT - 1)), {})

    def test_prefill_record(self):
        best = best_after({}, self.entry(prompt_tokens=BEST_MIN_READ + 100, reused=100, prompt_ms=1000.0))
        self.assertEqual(best["prefill"], {"tok_s": float(BEST_MIN_READ), "id": "r_0001", "time": 1.0,
                                           "read_tokens": BEST_MIN_READ})
        too_fast = self.entry(prompt_tokens=BEST_MAX_READ_TOK_S * 2, prompt_ms=1000.0)
        self.assertNotIn("prefill", best_after({}, too_fast))

    def test_the_input_stays(self):
        best = {}
        best_after(best, self.entry())
        self.assertEqual(best, {})


class MachineTest(unittest.TestCase):
    def test_gpu_and_ram(self):
        tel = {"now": {"gpus": [{"mem_used": 2 ** 30, "mem_total": 2 ** 32, "util": 7, "temp": 50, "power": 30}],
                       "ram_used": 3 * 2 ** 30, "ram_total": 2 ** 35},
               "static": {"gpus": [{"name": "card"}]}}
        m = machine_view(tel, 12.7)
        self.assertEqual(m["at"], 12)
        self.assertEqual(m["gpu"], {"name": "card", "used_mib": 1024, "total_mib": 4096, "util_pct": 7, "temp_c": 50,
                                    "power_w": 30})
        self.assertEqual(m["ram"], {"used_gib": 3.0, "total_gib": 32.0})

    def test_nothing_known(self):
        self.assertEqual(machine_view({"now": {}, "static": {}}, 1.0), {"at": 1, "gpu": None, "ram": None})


if __name__ == "__main__":
    unittest.main()
