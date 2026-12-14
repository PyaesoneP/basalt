"""The server's own routes: pages, status, metrics, logs and the control posts."""
from __future__ import annotations

import math
import os
import time
from urllib.parse import parse_qs, urlsplit

from serve.api.logs import stream_logs
from serve import ROOT
from serve.engine.errors import ClientGone, EngineDied, EngineStuck, GpuBusy, ModelBusy
from serve.live import AnswerNowRefused
from serve.monitor import clear as clear_monitor, gather
from serve.service import LOG_FIRST_LINES, LOG_MAX_LINES
from serve.util.ui_state import stream_state


# What this server offers beyond the OpenAI, Anthropic and llama.cpp APIs, listed under /props "basalt"
CAPABILITIES = ["answer_now", "logprobs", "documents"]


class PageRoutes:
    """The server's own routes: the web pages and their files, status, metrics, logs and the control posts (load,
    unload, pricing, totals, answer now, VRAM).  A mixin of Handler: each method answers one request on it."""

    def _send_body(self, body: bytes, content_type: str, cache: str | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        if cache is not None:
            self.send_header("Cache-Control", cache)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _get_font(self, name):
        f = ROOT / "serve" / "web" / "fonts" / name
        if "/" in name or "\\" in name or not name.endswith(".woff2") or not f.is_file():
            self._json(404, {"error": {"message": "not found"}})
            return
        self._send_body(f.read_bytes(), "font/woff2", "max-age=86400")

    def _get_web(self, name):
        types = {".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".svg": "image/svg+xml", ".png": "image/png"}
        f = ROOT / "serve" / "web" / name
        ext = os.path.splitext(name)[1]
        if "/" in name or "\\" in name or ext not in types or not f.is_file():
            self._json(404, {"error": {"message": "not found"}})
            return
        self._send_body(f.read_bytes(), types[ext], "no-cache")

    def _get_index(self):
        self._send_body((ROOT / "serve" / "web" / "index.html").read_bytes(), "text/html; charset=utf-8")

    def _get_monitor_page(self):                        # the page is inert without the data, so it needs no key
        self._send_body((ROOT / "serve" / "web" / "monitor.html").read_bytes(), "text/html; charset=utf-8")

    def _get_monitor(self):
        if not self._authorized():
            return self._json(401, {"error": {"message": "unauthorized"}})
        q = parse_qs(urlsplit(self.path).query)
        rid = (q.get("id") or [None])[0]
        data = gather(self.router.services, rid)
        if rid is not None and data is None:
            return self._json(404, {"error": {"message": "request not found"}})
        return self._json(200, data)

    def _get_metrics(self):
        if not self._authorized():
            return
        qs = parse_qs(urlsplit(self.path).query)
        name = qs.get("model", [None])[0]
        fmt = qs.get("format", [None])[0]
        from serve.prometheus import CONTENT_TYPE as PROM_CT, render_prometheus, wants_prometheus
        if wants_prometheus(self.headers.get("Accept"), fmt):
            if name is not None:
                svcs = [self.router.service_for(name)]
                if svcs[0] is None:
                    self._json(404, {"error": {"message": "model not found"}})
                    return
            else:
                svcs = list(self.router.services) if hasattr(self.router, "services") else [self.router.shown()]
            entries = [(self.router.metrics(s), s.prom_snapshot()) for s in svcs]
            self._send_body(render_prometheus(entries).encode("utf-8"), PROM_CT, "no-cache")
            return
        shown = self.router.shown() if name is None else self.router.service_for(name)
        if shown is None:
            self._json(404, {"error": {"message": "model not found"}})
        else:
            self._json(200, self.router.metrics(shown))

    def _get_logs(self):
        if self._authorized():
            self._logs()

    def _get_logs_stream(self):
        if self._authorized():
            stream_logs(self, self.front.logs)

    def _get_state_stream(self):
        if self._authorized():
            stream_state(self, self.server.ui_state)

    def _get_health(self):
        shown = self.router.shown()
        load = shown.load_progress()
        self._json(200, {"status": "ok", "max_context": shown.engine.max_context, "model": shown.model,
                         "images": shown.vision is not None, "api_key": bool(self.front.api_key),
                         "loaded": shown.loaded(), "loading": shown.loading, "service": "basalt",
                         "percent": load.get("percent") if load else None, "swap": self.router.swap_status()})

    def _get_status(self):
        if not self._authorized():                  # it shows the last answer's tail
            return
        shown = self.router.shown()
        with shown.status_lock:
            s = dict(shown.status)
        now = time.time()
        if s.get("busy"):
            s["elapsed_s"] = round(now - s["started"], 1)
            if s.get("first_token"):
                s["tokens_per_s"] = round(shown._tok_s(), 1)
                s["tokens_per_s_mean"] = round(shown._tok_s_mean(), 1)
        for k in ("started", "first_token"):
            s.pop(k, None)
        self._json(200, s)

    def _get_version(self):
        self._json(200, {"result": "KoboldCpp", "version": "1.122.1-basalt-raw"})

    def _get_models(self):
        if self._authorized():
            models = self.router.models()
            # "data" is the OpenAI list shape; "models" is what newer Codex builds decode
            self._json(200, {"object": "list", "data": models, "models": models})

    def _get_props(self):
        if self._authorized():
            self._props()

    def _get_slots(self):
        if self._authorized():
            shown = self.router.shown()
            loaded = not hasattr(shown.engine, "alive") or shown.engine.alive()
            self._json(200, shown.slot_table()[0] if loaded else [])

    def _get_v1_status(self):
        if self._authorized():
            self._json(200, {**self.router.shown().v1_status(), "models": self.router.models(), "swap": self.router.swap_status()})

    def _post_monitor_clear(self):
        self._json(200, clear_monitor(self.router.services))

    def _post_unload(self):                             # unload between requests
        try:
            r = self.router.unload(self.router.shown())
        except EngineStuck as e:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            return
        self._json(409 if r == "busy" else 200, {"status": r})

    def _post_load(self):                               # load ahead of a request
        self.svc = self.router.shown()
        try:
            self._take_turn()
            self.svc.load()
            self._json(200, {"status": "loaded"})
        except (GpuBusy, EngineDied) as e:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})
        except ClientGone:
            pass
        finally:
            self._end_request()

    def _post_model_load(self, path, req):
        target = self.router.shown() if req.get("model") is None else self.router.service_for(req["model"])
        if target is None:
            self._json(404, {"error": {"message": "model not found"}})
            return
        self.svc = target
        if path in ("/v1/unload", "/models/unload"):
            result = self.router.unload(target)
            if result == "busy":
                raise ModelBusy("a request is running or queued")
        elif target.loading:                 # a load in progress: wait for it like any request
            self._take_turn()
            target.load()
            result = "loaded"
        else:
            self._take_turn()                # another model's turn: this load waits for it
            if not target.fifo.acquire(blocking=False):
                raise ModelBusy("a request is running or queued")
            try:
                with target.status_lock:
                    if target.status.get("busy") or target.status.get("queued"):
                        raise ModelBusy("a request is running or queued")
                target.ensure_loaded()
                target.last_request_at = time.time()
            finally:
                target.fifo.release()
            result = "loaded"
        self._json(200, {"status": result, **target.v1_status()})

    def _post_pricing(self, path, req):
        shown = self.router.shown()
        updates: dict[str, float | None] = {}
        for field in ("cost_input_per_million", "cost_output_per_million",
                      "cost_cache_write_per_million", "cost_cache_hit_per_million"):
            if field in req:
                v = req[field]
                if v is not None:
                    if isinstance(v, bool) or not isinstance(v, (int, float)):
                        raise ValueError(f"{field}: a number or null")
                    if not math.isfinite(v):
                        raise ValueError(f"{field}: a finite number or null")
                    if v < 0:
                        raise ValueError(f"{field}: a non-negative number or null")
                updates[field] = float(v) if v is not None else None
        from serve.totals import totals_with_cost
        with shown.status_lock:
            for attr, val in updates.items():
                setattr(shown, attr, val)
            if shown.totals_path:
                shown._save_totals()
            totals = {"since": int(shown.started_at), "requests": shown.requests_done, **shown.totals}
            totals_with_cost(totals, shown.cost_input_per_million, shown.cost_output_per_million,
                             shown.cost_cache_write_per_million, shown.cost_cache_hit_per_million)
        self._json(200, {"status": "ok", "changed": list(updates), "totals": totals})

    def _post_totals_reset(self, path, req):
        shown = self.router.shown()
        if not shown.totals_path:
            self._json(400, {"error": {"message": "no totals file configured"}})
            return
        from serve.totals import totals_reset_file
        with shown.status_lock:
            prev = totals_reset_file(shown.totals_path)
            shown.totals = {"prompt": 0, "reused": 0, "written": 0, "prompt_ms": 0.0, "decode_ms": 0.0}
            shown.requests_done = 0
            shown.started_at = time.time()
            shown._save_totals()
        self._json(200, {"status": "reset", "previous": str(prev) if prev else None})

    def _post_answer_now(self, path, req):
        rid = req.get("request_id")
        if rid is not None and not isinstance(rid, str):
            raise ValueError("request_id: a string")
        try:
            self._json(200, self.router.live.answer_now(rid, None if rid else self._session_id(req)))
        except AnswerNowRefused as e:
            self._json(e.status, e.body())

    def _post_vram(self, path, req):
        r = req.get("reserve_mib")
        if r is not None and (isinstance(r, bool) or not isinstance(r, int) or r < 0):
            raise ValueError("reserve_mib: a whole number of MiB (0 or more), or null for the start's")
        try:
            out = self.router.vram(r)
            self._json(202 if out.get("status") == "pending" else 200, out)
        except EngineDied as e:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})

    def _props(self):
        name = parse_qs(urlsplit(self.path).query).get("model", [None])[0]
        svc = self.router.shown() if name is None else self.router.service_for(name)
        if svc is None:
            self._json(404, {"error": {"message": "model not found"}})
            return
        try:
            if not self.router.multi:
                svc.wait_load()                          # a load in progress is waited for, not refused
        except (GpuBusy, EngineDied) as e:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})
            return
        if not svc.loaded() and not getattr(svc.engine, "unloaded", False):
            self._json(503, {"error": {"message": "the engine is not running"}})
            return
        names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
        params = {names.get(k, k): v for k, v in svc.sampling_defaults.items()
                  if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                           "presence_penalty", "frequency_penalty", "penalty_last_n")}
        params["n_predict"] = -1
        props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                 "total_slots": svc.slot_stats()["total"], "model_alias": svc.model, "chat_template": svc.template.source,
                 "modalities": {"vision": svc.vision is not None, "video": svc.video_on()},
                 "models_autoload": hasattr(svc.engine, "restart"),
                 "is_sleeping": not svc.loaded(), "chat_template_caps": dict(svc.dialect.caps)}
        if getattr(svc.engine, "model_path", None):
            props["model_path"] = svc.engine.model_path
        version = getattr(svc.engine, "info", {}).get("version")
        if version:
            props["build_info"] = "basalt " + str(version)
        # "video" only where a video can be read: image input on, a model that reads video, FFmpeg found
        props["basalt"] = {"version": str(version) if version else None,
                           "capabilities": list(CAPABILITIES) + (["video"] if svc.video_on() else [])}
        self._json(200, props)

    def _logs(self):
        """GET /api/logs?after=<id>&limit=<n>: the newest lines after that id, and the newest id."""
        query = parse_qs(urlsplit(self.path).query)

        def number(name, default):
            try:
                return max(0, int(query.get(name, [default])[0]))
            except ValueError:
                return default
        after = number("after", None) if "after" in query else None
        limit = min(number("limit", LOG_FIRST_LINES), LOG_MAX_LINES) if after is None else \
            min(number("limit", LOG_MAX_LINES), LOG_MAX_LINES)
        lines, last = self.front.logs.since(after or 0, limit)
        self._json(200, {"lines": lines, "last": last})

    def _sse(self):
        if self.sse_open:
            return
        self.sse_open = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")   # proxies pass each event at once
        self._cors()
        self.end_headers()
