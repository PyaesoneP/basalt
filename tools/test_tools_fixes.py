"""Unit tests for serve_soak, greedy_identity, ppl_gate and CMake invariants."""
import argparse
import contextlib
import io
import json
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import greedy_identity as gi  # noqa: E402
import model_file as mf  # noqa: E402
import ppl_gate as ppl  # noqa: E402
import serve_soak as soak  # noqa: E402


class TestServeSoak(unittest.TestCase):
    def _start_server(self, hang_chat=False):
        unblock = threading.Event()

        class TestLogitRows(unittest.TestCase):
    def test_rows_are_compared_by_request_and_position(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d) / "err"
            log.write_text("a line\nLH -1 5 aa\nLH -1 6 bb\nLH -1 7 cc\nLH -1 2 dd\n")
            ref = gi.logit_rows(log)
        self.assertEqual(ref, [{5: "aa", 6: "bb", 7: "cc"}, {2: "dd"}])
        new = [{6: "bb", 7: "cc", 8: "ee"}, {2: "dd"}]
        self.assertIsNone(gi.first_difference(ref, new, [2, 1]))           # rows of one engine alone do not count
        self.assertIn("only 2 rows", gi.first_difference(ref, new, [3, 1]))
        self.assertIn("1 requests", gi.first_difference(ref[:1], new, [2, 1]))
        new[0][7] = "xx"
        self.assertEqual(gi.first_difference(ref, new, [2, 1]), "request 0, position 7")


class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "test-model"}]}).encode()
                elif self.path == "/slots":
                    body = json.dumps([{"n_ctx": 8192, "is_processing": False}]).encode()
                else:
                    body = b"{}"
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                if self.path == "/v1/messages/count_tokens":
                    body = json.dumps({"input_tokens": 100}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if hang_chat:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    unblock.wait(5)
                    return
                if self.path == "/v1/chat/completions":
                    payload = (
                        'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
                        'data: {"usage":{"completion_tokens":1},"choices":[]}\n\n'
                        'data: [DONE]\n\n'
                    ).encode()
                else:
                    payload = (
                        'data: {"type":"content_block_delta","delta":{"text":"ok"}}\n\n'
                        'data: {"type":"message_delta","usage":{"output_tokens":1}}\n\n'
                    ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *a):
                pass

        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        return srv, unblock, f"http://127.0.0.1:{srv.server_port}"

    def test_is_bad_flags_hung_and_unsuccessful_requests(self):
        q = soak.Req("openai", "chat")
        self.assertTrue(soak.is_bad(q))  # not done -> bad
        q.done = True
        self.assertTrue(soak.is_bad(q))  # status None != 200 -> bad
        q.status = 200
        self.assertFalse(soak.is_bad(q))
        q.err = "stream error"
        self.assertTrue(soak.is_bad(q))
        q.cancelled = True
        self.assertTrue(soak.is_bad(q))  # cancelled with error -> still bad
        q.err = None
        self.assertFalse(soak.is_bad(q))  # cleanly cancelled -> ok
        q400 = soak.Req("openai", "over")
        q400.expect = 400
        q400.status = 400
        q400.err = "too long"
        q400.done = True
        self.assertFalse(soak.is_bad(q400))

    def test_run_topics_returns_nonzero_on_hang_and_zero_on_ok(self):
        srv_ok, _, base_ok = self._start_server(hang_chat=False)
        try:
            a = argparse.Namespace(base=base_ok, secs=0.2, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=2), 0)
        finally:
            soak._SERVED.pop(base_ok, None)
            srv_ok.shutdown()
            srv_ok.server_close()

        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            a = argparse.Namespace(base=base_hang, secs=0.1, streams=1, max_tokens=16, bin=10)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(soak.run_topics(a, join_timeout=0.2), 1)
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()

    def test_run_soak_returns_nonzero_on_hang_and_closes_log(self):
        srv_hang, unblock, base_hang = self._start_server(hang_chat=True)
        try:
            with tempfile.TemporaryDirectory() as d:
                out_log = Path(d) / "soak.jsonl"
                a = argparse.Namespace(base=base_hang, secs=0.25, pgid=0, out=str(out_log),
                                       images=False, seed=1, sample_s=1, stuck_s=90)
                with contextlib.redirect_stdout(io.StringIO()):
                    rc = soak.run_soak(a, grace_s=0.1, post_stop_s=0.05, final_sleep_s=0)
                self.assertEqual(rc, 1)
                self.assertTrue(out_log.is_file())
                out_log.unlink()  # the log handle was closed
        finally:
            unblock.set()
            soak._SERVED.pop(base_hang, None)
            srv_hang.shutdown()
            srv_hang.server_close()


class TestGreedyIdentity(unittest.TestCase):
    def _make_pack(self, path: Path, arch: str) -> None:
        w = mf.ModelWriter(str(path))
        w.add_bytes("meta", json.dumps({"version": 2, "gguf_kv": {"general.architecture": arch}}).encode())
        w.close()

    def test_model_aware_flags(self):
        with tempfile.TemporaryDirectory() as d:
            for arch, expect_pinned in (("qwen4exp", True), ("deepseek41", False), ("hy_v4_flash", False),
                                        ("inkling2", False), ("qwen35", False)):
                p = Path(d) / f"{arch}.basalt"
                self._make_pack(p, arch)
                args = gi.build_args(str(p), [])
                if expect_pinned:
                    self.assertIn("--adapt-swaps", args, arch)
                else:
                    self.assertNotIn("--adapt-swaps", args, arch)
            # Unknown/unreadable path omits qwen4exp-only flags and still honors explicit extra overrides.
            other = gi.build_args(str(Path(d) / "missing.basalt"), ["--max-context", "4096"])
            self.assertNotIn("--adapt-swaps", other)
            self.assertEqual(other[other.index("--max-context") + 1], "4096")


class TestPplGate(unittest.TestCase):
    @staticmethod
    def _row(chunk, pos, nll, nllb, kld, same=1, top="10", dlp=0.01):
        return f"{chunk}\t{pos}\t1\t{nll}\t{nllb}\t{kld}\t{same}\t{top}\t{top}\t{dlp}\n"

    def test_summary_and_diff_do_not_mask_nan(self):
        with tempfile.TemporaryDirectory() as d:
            p1 = Path(d) / "a.tsv"
            p2 = Path(d) / "b.tsv"
            p1.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, "nan") + self._row(0, 2, 1.1, 1.1, 0.02))
            p2.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, 1.2, 1.2, 0.02) + self._row(0, 2, 1.1, 1.1, 0.02))
            rep = ppl.summary(str(p1))
            self.assertIn("KLD mean nan  median nan  p99 nan  max nan", rep)
            self.assertIn("WARNING: 1 row(s) contain non-finite values", rep)

            # Row 0 is finite and identical (0.0); row 1 has NaN so max |dKLD| must be nan, not 0.000000.
            df = ppl.diff(str(p1), str(p2))
            self.assertIn("max |dKLD| nan", df)
            self.assertIn("first difference chunk 0 pos 1", df)

            # Two matching NaN rows must not be counted as identical either.
            df_both = ppl.diff(str(p1), str(p1))
            self.assertIn("identical 2 (66.67%)", df_both)
            self.assertIn("max |dKLD| nan", df_both)

            # NaN in NLL must propagate to se (never masked to 0.0 by max(0.0, nan)).
            p3 = Path(d) / "nll_nan.tsv"
            p3.write_text(self._row(0, 0, 1.0, 1.0, 0.01) + self._row(0, 1, "nan", 1.0, 0.01))
            rep3 = ppl.summary(str(p3))
            self.assertIn("PPL nan +/- nan", rep3)

    def test_run_early_err_exits_promptly_and_closes_log(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            base = tmp / "base.kld"
            # _logits_ + (n_ctx=4, n_vocab=16, n_chunk=1) + 4 int32 tokens
            base.write_bytes(b"_logits_" + struct.pack("<Iii4i", 4, 16, 1, 1, 2, 3, 4))
            fake_engine = tmp / "fake_engine.py"
            fake_engine.write_text(
                "import sys\n"
                "print('READY', flush=True)\n"
                "for line in sys.stdin:\n"
                "    if line.startswith('GEN '):\n"
                "        print('ERR synthetic failure', flush=True)\n"
                "    elif line.startswith('QUIT'):\n"
                "        break\n",
                encoding="utf-8",
            )
            out_dir = tmp / "out"
            a = argparse.Namespace(
                model=str(tmp / "m.basalt"),
                architecture="other",
                engine_bin=sys.executable,
                base=str(base),
                out=str(out_dir),
                chunks=1,
                t=2,
                progress=0,
                engine_args=[],
            )
            real_popen = subprocess.Popen

            def wrap_popen(cmd, **kw):
                return real_popen([sys.executable, str(fake_engine)], **kw)

            t0 = time.monotonic()
            with mock.patch.object(subprocess, "Popen", side_effect=wrap_popen), \
                    contextlib.redirect_stdout(io.StringIO()):
                rc = ppl.run(a)
            elapsed = time.monotonic() - t0
            self.assertEqual(rc, 1)
            self.assertLess(elapsed, 5.0)
            (out_dir / "engine.log").unlink()  # the log handle was closed


class TestCMakeInvariants(unittest.TestCase):
    def test_cmake_ordering_and_labels(self):
        tests = (ROOT / "tests/tests.cmake").read_text(encoding="utf-8")
        self.assertLess(tests.index("find_package(Python3 COMPONENTS Interpreter QUIET)"),
                        tests.index("if(BASALT_STDIN_STOP_MODEL AND Python3_Interpreter_FOUND)"))
        self.assertIn('BASALT_BENCH_BUILD_TYPE="$<CONFIG>"', (ROOT / "src/program/program.cmake").read_text(encoding="utf-8"))
        files = [ROOT / "CMakeLists.txt"] + sorted(ROOT.glob("cmake/*.cmake")) + sorted(ROOT.glob("src/**/*.cmake")) + \
            sorted(ROOT.glob("tests/**/*.cmake"))
        cmake = "\n".join(f.read_text(encoding="utf-8") for f in files)
        # Every standalone add_test outside _basalt_labelled_test must carry a cpu/gpu label.
        raw_add_tests = re.findall(r"^\s*add_test\((.*)\)$", cmake, re.M)
        # _basalt_labelled_test(${ARGN}), then the checks of the tree's text (labelled cpu)
        names = re.findall(r"^NAME (\w+)", "\n".join(raw_add_tests), re.M)
        self.assertEqual((len(raw_add_tests), sorted(names)), (3, ["layers", "model_layering"]))
        for name in names:
            self.assertIn(f"set_property(TEST {name} APPEND PROPERTY LABELS cpu)", cmake)


if __name__ == "__main__":
    unittest.main()
