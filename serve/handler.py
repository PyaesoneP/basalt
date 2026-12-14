"""The HTTP server and its request handler: routes, authentication, CORS and streaming."""
from __future__ import annotations

import json
import re
import select
import socket
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from serve.api.responses import error_body as responses_error_body
from serve.api.documents import sources as document_sources
from serve.engine.errors import ClientGone, EngineDied, EngineError, EngineStarting, EngineStuck, GpuBusy, ModelBusy
from serve.security import host_allowed, host_names_for, key_matches, origin_allowed, peer_of, remote_reason
from serve.router import Router
from serve.service import QUEUE_BEAT_S, Service
from serve.util.ui_state import UIState
from serve.routes.chat import ChatRoutes
from serve.routes.pages import PageRoutes


CONTROL_BODY_MAX = 64 << 10                 # the body limit for control routes (/load, /unload, /api/pricing, ...)
# Routes that mutate server/model state: require JSON + same-origin (or trusted origin) before reading any body
OWN_PAGE_ROUTES = {
    "/api/monitor/clear": "the request monitor can be cleared",
    "/unload": "the model can be loaded or unloaded",
    "/load": "the model can be loaded or unloaded",
    "/v1/load": "the model can be loaded or unloaded",
    "/v1/unload": "the model can be loaded or unloaded",
    "/models/load": "the model can be loaded or unloaded",
    "/models/unload": "the model can be loaded or unloaded",
    "/api/pricing": "pricing can be changed",
    "/api/totals-reset": "totals can be reset",
    "/v1/vram": "the VRAM reserve can be changed",
}
_CORS_HEADER_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z, ]+")
TURN_POLL_S = 0.5                           # how soon a request waiting for its turn notices its client left
# The longest a connection may stay silent before its handler thread gives it up. Without one, a client whose
# connection died without a close (a laptop sleeping, a link dropping mid-body) left the thread blocked in
# rfile.read() for the life of the server: the request never reached the engine and the thread was lost. It is a
# per-read deadline, not a total one - a slow client that keeps sending bytes is never cut off. A header read that
# expires is ended by handle_one_request itself; a body that stops arriving is the 408 in _body.
HTTP_BODY_S = 60.0
# Anthropic clients add /v1/messages to their base URL themselves, so a base URL that already ends in /v1 makes them
# post /v1/v1/messages. These two paths mean the same as the real ones; nothing else is aliased.
V1_V1_ALIASES = {"/v1/v1/messages": "/v1/messages", "/v1/v1/messages/count_tokens": "/v1/messages/count_tokens"}


class BadBody(Exception):
    """A request body that cannot be read (malformed or oversized): the status and the sentence."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def request_path(target: str) -> str:
    """The route of a request target: no query, no trailing slash, and a doubled /v1 of the two Anthropic paths undone."""
    path = target.split("?")[0].rstrip("/")
    return V1_V1_ALIASES.get(path, path)


def _size_text(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


class Handler(ChatRoutes, PageRoutes, BaseHTTPRequestHandler):
    """A request: routes, authentication, CORS and streaming.  make_handler binds `router` and `front`."""
    router: Router = None                               # the models served, their turns and the live requests
    front: Service = None                               # the settings every model shares (the router's front service)

    protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
    timeout = HTTP_BODY_S                               # StreamRequestHandler.setup puts it on the connection:
    # every header, body read and write carries the deadline, so no half-open client holds a thread forever
    disable_nagle_algorithm = True                      # streamed events go at once: no waiting for a coalesced segment

    watch_done = None                                   # stops this request's disconnect watcher
    cancel = None                                       # set when the client left
    turn = None                                         # this request's router turn
    sse_open = False                                    # the stream's headers went out
    live = None                                         # this request's entry in router.live (answer now)

    # a request's session identity, the headers a load balancer names its flows by (tinyllb's order), then the
    # request body's own field; the slot the engine runs a conversation in follows it.  The grok build CLI names
    # its conversations with x-grok-conv-id / x-grok-session-id on every request, to any base URL.  Deliberately
    # not here: x-client-request-id, which identifies one request and would give every turn a session of its own.
    SESSION_HEADERS = ("x-llm-flow-id", "x-claude-code-session-id", "x-session-id", "x-session-affinity",
                       "x-grok-conv-id", "x-grok-session-id")

    def _session_id(self, req) -> str | None:
        """The conversation this request belongs to, or None when it names no session (admission is prompt-only)."""
        for h in self.SESSION_HEADERS:
            v = (self.headers.get(h) or "").strip()
            if v:
                return v
        v = req.get("session_id") if isinstance(req, dict) else None
        return v if isinstance(v, str) and v else None

    def log_message(self, fmt, *args):
        pass

    def end_headers(self):
        """A chat response names its request id."""
        if self.live is not None:
            self.send_header("X-Request-Id", self.live.id)
        super().end_headers()

    def _open_live(self, rid: str, req: dict) -> None:
        """Register this request under its response id (and the client's x-client-request-id) for answer now."""
        client = (self.headers.get("x-client-request-id") or "").strip()[:256] or None
        self.live = self.router.live.open(rid, self._session_id(req), client)

    def parse_request(self):
        """Without an API key, check the Host header (DNS-rebinding protection); a key makes the check moot."""
        if not super().parse_request():
            return False
        host = self.headers.get("Host")
        if self.front.api_key or host_allowed(host, self.front.host_names, "*" in self.front.allowed_hosts):
            return True
        print(f"[server] error: refused Host {host!r} from {self.client_address[0]} "
              f"(--api-key KEY, or --allowed-host)",
              flush=True)
        self._json(403, {"error": {"type": "forbidden", "message":
                         f"Host {host!r} is not allowed (DNS rebinding protection). Reaching the server under this "
                         f"name on purpose? Start the server with --allowed-host NAME, "
                         f"or with --api-key KEY, which turns this check off"}})
        return False

    def _chunked(self) -> bool:
        """The body is sent as Transfer-Encoding: chunked (it wins over a Content-Length, RFC 9112)."""
        te = self.headers.get("Transfer-Encoding", "") or ""
        return te.split(",")[-1].strip().lower() == "chunked"

    def _read(self, n: int) -> bytes:
        """rfile.read with the stalled client named: the handler's timeout (HTTP_BODY_S) turns a connection that
        stopped arriving into a 408 and gives the thread back, instead of holding it for the life of the server."""
        try:
            return self.rfile.read(n)
        except (TimeoutError, OSError) as e:
            self.close_connection = True
            raise BadBody(408, "the request body stopped arriving") from e

    def _readline(self, n: int) -> bytes:
        """rfile.readline under the same deadline."""
        try:
            return self.rfile.readline(n)
        except (TimeoutError, OSError) as e:
            self.close_connection = True
            raise BadBody(408, "the request body stopped arriving") from e

    def _read_chunked(self, limit: int, keep: bool = True) -> bytes:
        """Decode a chunked body: at most `limit` bytes (413 beyond it; the size is checked before a chunk is
        read, so a huge announced chunk is never allocated), 400 for a malformed one. keep=False drops it."""
        parts, total = [], 0
        while True:
            line = self._readline(1025)
            if not line.endswith(b"\n"):
                raise BadBody(400, "malformed chunked request body")
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise BadBody(400, "malformed chunk size in the request body") from None
            if size < 0:
                raise BadBody(400, "malformed chunk size in the request body")
            if size == 0:
                for _ in range(64):                       # the trailers, up to the blank line
                    if self._readline(8193).strip() == b"":
                        break
                return b"".join(parts)
            total += size
            if total > limit:
                self.close_connection = True
                raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
            left = size
            while left > 0:
                piece = self._read(min(left, 1 << 20))
                if not piece:
                    raise BadBody(400, "the chunked request body ended early")
                left -= len(piece)
                if keep:
                    parts.append(piece)
            if self._read(2) != b"\r\n":
                raise BadBody(400, "malformed chunked request body")

    def _body(self, limit: int | None = None) -> bytes:
        """The request body, chunked or by Content-Length, at most `limit` (default self.front.max_payload) bytes."""
        limit = self.front.max_payload if limit is None else min(limit, self.front.max_payload)
        if self._chunked():
            return self._read_chunked(limit)
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            raise BadBody(400, "invalid Content-Length") from None
        if length < 0:
            raise BadBody(400, "invalid Content-Length")
        if length > limit:
            self.close_connection = True
            raise BadBody(413, f"the request body is larger than {_size_text(limit)}")
        return self._read(length)

    def _is_json_content_type(self) -> bool:
        return (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower() == "application/json"

    def _foreign_page(self) -> bool:
        """Without an API key, refuse a /v1 or tokenizer POST from another site's page: its Origin must be
        allowed (no Origin is fine) and, with one, the body must be JSON."""
        origin = self.headers.get("Origin")
        if self.front.api_key or not origin:
            return False
        if not origin_allowed(origin, self.headers.get("Host"), self.front.host_names,
                              [*self.front.trusted_origins, *self.front.cors_origins]):
            print(f"[server] error: refused a request from web page {origin!r} "
                  f"(--api-key KEY, --allowed-host, --cors-origin)", flush=True)
            self._json(403, {"error": {"type": "forbidden", "message":
                             f"web pages of {origin} may not use this server without an API key; start the server with --api-key KEY, "
                             f"or add the page's host with --allowed-host (or its origin with --cors-origin)"}})
            return True
        if not self._is_json_content_type():
            self._json(415, {"error": {"message": "send application/json"}})
            return True
        return False

    def _image_access(self):
        """What this request may name as an image, from its own connection."""
        why = "remote-only" if self.front.image_sources.remote_only else remote_reason(self.client_address, self.headers)
        return replace(self.front.image_sources, local=not why, why=why, peer=peer_of(self.client_address))

    def _client_cancel(self) -> threading.Event:
        """The event set when this request's client hangs up, watched from the first call."""
        if self.cancel is None:
            self.cancel = threading.Event()
            self._watch_client(self.cancel)
        return self.cancel

    def _take_turn(self, stream: bool = False) -> None:
        """Wait for this request's model to be loaded and its turn to come, which may take a swap. A stream gets
        its headers and keep-alives while it waits; a client that leaves gives its place up (ClientGone)."""
        self.turn = self.router.join(self.svc)
        if self.router.wait(self.turn, 0):
            return
        cancel, beat = self._client_cancel(), time.monotonic()
        while not self.router.wait(self.turn, TURN_POLL_S):
            if cancel.is_set():
                raise ClientGone
            if stream and time.monotonic() - beat >= QUEUE_BEAT_S:
                beat = time.monotonic()
                try:
                    self._sse()
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                except OSError:
                    raise ClientGone from None

    def _watch_client(self, cancel: threading.Event) -> None:
        """Cancel the request when its client hangs up, polling every 0.5 s: a readable socket with nothing to
        read is EOF (the request is fully read, so data is not a hang-up)."""
        done = self.watch_done = threading.Event()
        sock = self.connection

        def watch():
            while not done.wait(0.5) and not cancel.is_set():
                try:
                    readable, _, _ = select.select([sock], [], [], 0)
                    gone = bool(readable) and sock.recv(1, socket.MSG_PEEK) == b""
                except (ConnectionError, TimeoutError):
                    gone = True
                except (OSError, ValueError):            # socket closed: the request has ended
                    return
                if gone:
                    cancel.set()
                    return

        threading.Thread(target=watch, daemon=True, name="client-watch").start()

    def _cors(self):
        """CORS headers, only for /v1/* and a listed origin."""
        if not self.front.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
            return
        origin = (self.headers.get("Origin") or "").rstrip("/")
        if "*" in self.front.cors_origins:
            allow = "*"
        elif origin and origin in self.front.cors_origins:
            allow = origin
            self.send_header("Vary", "Origin")
        else:
            return
        self.send_header("Access-Control-Allow-Origin", allow)
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        # echo the requested headers: "*" does not cover Authorization
        asked = (self.headers.get("Access-Control-Request-Headers") or "").strip()
        if not asked or len(asked) > 4096 or not _CORS_HEADER_RE.fullmatch(asked):
            asked = "Authorization, Content-Type, x-api-key, anthropic-version, anthropic-beta"
        self.send_header("Access-Control-Allow-Headers", asked)
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Access-Control-Expose-Headers", "X-Request-Id")    # readable by a page's script

    def do_OPTIONS(self):
        # preflights carry no credentials, so no API key check
        self.send_response(204)
        self._cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _stream_error(self, obj) -> None:
        """An error after the stream's headers went out (a request that waited for a swap), in the API's own form."""
        path = request_path(self.path)
        err = obj.get("error") if isinstance(obj.get("error"), dict) else {"message": str(obj)}
        if path == "/v1/messages":
            data = b"event: error\ndata: " + json.dumps({"type": "error", "error": err}, ensure_ascii=False).encode() + b"\n\n"
        elif path == "/v1/responses":
            data = b"event: error\ndata: " + json.dumps({"type": "error", "code": err.get("code"), "message": err.get("message")},
                                                        ensure_ascii=False).encode() + b"\n\n"
        else:
            data = b"data: " + json.dumps({"error": err}, ensure_ascii=False).encode() + b"\n\ndata: [DONE]\n\n"
        self.wfile.write(data)

    def _json(self, code, obj):
        if getattr(self, "svc", None) is not None:
            self.svc.monitor.json(code, obj)
        if self.sse_open:
            return self._stream_error(obj)
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self._cors()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _died(self, e) -> str:
        """An engine error's message; the restart hint applies while the server runs."""
        return str(e) if self.router.stopping else f"{e}; the next request restarts it"

    def _authorized(self) -> bool:
        if not self.front.api_key:
            return True
        auth = self.headers.get("Authorization", "")
        given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
        if key_matches(given, self.front.api_key):
            return True
        self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
        return False

    # GET: the static files under a prefix, then the routes by path (each method checks the key where one is needed)
    GET_PREFIXES = (("/fonts/", "_get_font"), ("/web/", "_get_web"))
    GET_ROUTES = {
        "": "_get_index", "/api-monitor": "_get_monitor_page", "/api/monitor": "_get_monitor", "/metrics": "_get_metrics",
        "/api/logs": "_get_logs", "/api/logs/stream": "_get_logs_stream", "/api/state/stream": "_get_state_stream",
        "/health": "_get_health", "/api/health": "_get_health", "/status": "_get_status",
        "/api/extra/version": "_get_version", "/v1/models": "_get_models", "/models": "_get_models",
        "/props": "_get_props", "/slots": "_get_slots", "/v1/status": "_get_v1_status",
    }

    def do_GET(self):
        path = request_path(self.path)
        for prefix, name in self.GET_PREFIXES:
            if path.startswith(prefix):
                return getattr(self, name)(path[len(prefix):])
        name = self.GET_ROUTES.get(path)
        if name is None:
            self._json(404, {"error": {"message": "not found"}})
            return
        getattr(self, name)()


    # POST: the control routes that run before any body is read, those that read a small JSON body, and the model
    # routes (a JSON body, a served model, the chat errors)
    POST_BEFORE_BODY = {"/api/monitor/clear": "_post_monitor_clear", "/unload": "_post_unload", "/load": "_post_load"}
    POST_CONTROL = {
        "/v1/load": "_post_model_load", "/v1/unload": "_post_model_load", "/models/load": "_post_model_load",
        "/models/unload": "_post_model_load", "/api/pricing": "_post_pricing", "/api/totals-reset": "_post_totals_reset",
        "/v1/answer_now": "_post_answer_now", "/v1/vram": "_post_vram",
    }
    POST_MODEL = {
        "/v1/responses": "_responses", "/v1/chat/completions": "_openai", "/v1/completions": "_completions",
        "/api/v1/generate": "_kobold_generate", "/api/extra/generate/stream": "_kobold_generate",
        "/api/extra/tokencount": "_tokencount", "/v1/messages": "_anthropic",
        "/v1/messages/count_tokens": "_count_tokens", "/tokenize": "_tokenize", "/detokenize": "_detokenize",
    }

    def do_POST(self):
        if not self._authorized():
            return
        path = request_path(self.path)   # clients post /v1/messages?beta=true
        if (path.startswith("/v1/") or path in ("/tokenize", "/detokenize")) and self._foreign_page():
            return
        # own page and JSON only before reading any body: a form POST from any site must not control the server
        own_what = OWN_PAGE_ROUTES.get(path)
        if own_what is not None and not self._own_page(own_what):
            return
        before = self.POST_BEFORE_BODY.get(path)
        if before is not None:
            if self._control_body():
                getattr(self, before)()
            return
        try:
            body_limit = CONTROL_BODY_MAX if own_what is not None else None
            req = json.loads(self._body(body_limit) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("send a JSON object")
            if path.startswith("/v1/responses/"):        # nothing is stored
                self._json(404, responses_error_body("this server keeps no responses (stateless); send the "
                                                     "whole conversation to POST /v1/responses", code="not_found"))
                return
            control = self.POST_CONTROL.get(path)
            if control is not None:
                getattr(self, control)(path, req)
                return
            requested = req.get("model")
            # llama.cpp's tokenizer routes name no model: the shown one's tokenizer, as /props describes it
            raw_model_optional = requested is None and path in (
                "/tokenize", "/detokenize", "/v1/completions", "/api/v1/generate",
                "/api/extra/generate/stream", "/api/extra/tokencount")
            self.svc = self.router.shown() if raw_model_optional else self.router.service_for(requested)
            if self.svc is None and not self.router.multi and isinstance(requested, str) and requested.strip():
                # One model loaded: the name cannot route anywhere else, so an unknown one is still served by it,
                # as Strata and llama.cpp's single-model servers do (#456). The reply names the served model, never
                # the requested one (below). A missing or blank name stays a 404: a conversation must name its model.
                self.svc = self.router.shown()
            if self.svc is None:
                self._unknown_model(path, requested)
                return
            if path in ("/v1/chat/completions", "/v1/messages", "/v1/responses"):
                self.svc.monitor.begin(path, req)
            self.svc.request_ctx.path = path
            self.svc.request_ctx.model = self.svc.model  # always the served name, never the requested one
            self.svc.request_ctx.arrived = time.time()   # arrival timestamp for end-to-end / TTFT histograms
            with document_sources(self._image_access()):   # a document by URL or path follows the image rules
                route = self.POST_MODEL.get(path)
                if route is None:
                    self._json(404, {"error": {"message": "not found"}})
                else:
                    getattr(self, route)(req)
        except EngineError as e:                         # the engine failed: not the request's fault
            if path == "/v1/responses":
                self._json(500, responses_error_body(str(e), "server_error", code="server_error"))
            else:
                self._json(500, {"error": {"type": "server_error", "message": str(e)}})
        except BadBody as e:
            if path == "/v1/responses":
                self._json(e.status, responses_error_body(str(e)))
            else:
                self._json(e.status, {"error": {"type": "invalid_request_error", "message": str(e)}})
        except ValueError as e:
            if path == "/v1/responses":
                self._json(400, responses_error_body(str(e)))
            else:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
        except ModelBusy as e:
            self._json(409, {"error": {"type": "model_busy", "message": str(e)}})
        except (GpuBusy, EngineStarting) as e:
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})
        except EngineDied as e:                          # before the answer started
            self._json(503, {"error": {"type": "server_error", "message": self._died(e)}})
        except EngineStuck as e:                         # the engine could not be ended
            self._json(503, {"error": {"type": "server_error", "message": str(e)}})
        except ClientGone:                               # it left while queued
            pass
        finally:
            self._end_request()


    def _end_request(self) -> None:
        if getattr(self, "svc", None) is not None:
            self.svc.monitor.finish()
        if self.turn is not None:
            self.router.leave(self.turn)
            self.turn = None
        if self.watch_done is not None:
            self.watch_done.set()
        if self.live is not None:
            self.router.live.close(self.live)


    def _control_body(self) -> bool:
        """Read the unused body before replying so the client sees no TCP reset."""
        chunked = self._chunked()
        length = 0
        if not chunked:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._json(400, {"error": {"message": "invalid Content-Length"}})
                return False
            if not 0 <= length <= CONTROL_BODY_MAX:
                self._json(413, {"error": {"message": "control request body is limited to 64 KiB"}})
                return False
        timeout = self.connection.gettimeout()
        try:
            self.connection.settimeout(2.0)
            if chunked:
                self._read_chunked(CONTROL_BODY_MAX, keep=False)
                complete = True
            else:
                complete = len(self.rfile.read(length)) == length
        except BadBody as e:
            self._json(e.status, {"error": {"message": f"control request: {e}"}})
            return False
        except OSError:
            complete = False
        finally:
            self.connection.settimeout(timeout)
        if not complete:
            self._json(400, {"error": {"message": "incomplete control request body"}})
        return complete

    def _own_page(self, what) -> bool:
        """Require a JSON body and no foreign Origin, so another site's page cannot control the model."""
        if not self._is_json_content_type():
            self._json(415, {"error": {"message": "send application/json"}})
            return False
        # Origin must be this server's address (http/https) or a trusted origin; proxy-added headers prove nothing
        origin = (self.headers.get("Origin") or "").strip().rstrip("/")
        if origin:
            host = (self.headers.get("Host") or "").strip().lower()
            scheme, sep, rest = origin.lower().partition("://")
            same_host = bool(sep and host and scheme in ("http", "https") and rest == host)
            trusted = any(origin.lower() == t.strip().rstrip("/").lower() for t in self.front.trusted_origins)
            if not same_host and not trusted:
                self._json(403, {"error": {"message": f"{what} only from the server's own page"}})
                return False
        return True


def make_handler(target: Service | Router) -> type[Handler]:
    """The request handler class for `target` (one service, or a router over several)."""
    router = target if isinstance(target, Router) else Router([target])
    # the connection deadline as it is when the handler is built
    return type("Handler", (Handler,), {"router": router, "front": router.front, "timeout": HTTP_BODY_S})


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    request_queue_size = 256      # socketserver's backlog of 5 resets some clients of a burst of simultaneous connections

    router: Router | None = None

    def __init__(self, server_address, request_handler_cls, *args, **kwargs):
        # socketserver only knows AF_INET; an IPv6 literal needs the other family, or the
        # bind fails with getaddrinfo and the port probe blames a port that is free
        if ":" in server_address[0]:
            self.address_family = socket.AF_INET6
        self.log_stop = threading.Event()
        super().__init__(server_address, request_handler_cls, *args, **kwargs)

    def shutdown(self):
        self.log_stop.set()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().shutdown()

    def server_close(self):
        self.log_stop.set()
        if getattr(self, "ui_state", None) is not None:
            self.ui_state.close()
        super().server_close()
        if self.router is not None:
            self.router.stop_telemetry()           # serve() started the sampler, so closing the server ends it

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a hang-up needs no stack trace
            super().handle_error(request, client_address)


def serve(target: Service | Router, host="127.0.0.1", port=8080) -> ThreadingHTTPServer:
    router = target if isinstance(target, Router) else Router([target])
    svc = router.front
    svc.host_names = host_names_for(host, svc.allowed_hosts, svc.trusted_origins)
    router.start_telemetry()
    httpd = Server((host, port), make_handler(router))
    httpd.router = router
    httpd.ui_state = UIState(router)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd
