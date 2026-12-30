"""OpenAI, Anthropic and Responses endpoints over engines that map token ids to tokens, one model loaded at a time.

    basalt serve --model FILE.basalt [--alias NAME] [--host H] [--port P] [--gpu 0] [--api-key KEY] ...
    python -m serve.server --model FILE.basalt --engine-bin bin/basalt ...
    python -m serve.server --config config.json          (each entry of its "models" is one model)
    python -m serve.server --mock-engine --port 8080

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel)` -> token ids. ProcessEngine keeps
one `basalt --serve` process resident; MockEngine is a scripted stand-in for tests. Prompts that do not fit the
context are rejected with a 400, never truncated.
"""
from __future__ import annotations

import functools
import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # also runnable as a script
from serve import ROOT, service  # noqa: E402
from serve.config import (build_parser, check_engine_flags,  # noqa: E402
                          engine_flags_of, grammar_words, model_line, model_settings, more_samplers_on,
                          sampling_defaults_from_config, sampling_items, shared_line, slots_text,
                          start_items, with_spec)
from serve.engine import process as engine_process  # noqa: E402
from serve.engine import suspend  # noqa: E402
from serve.engine.errors import EngineStartError  # noqa: E402
from serve.engine.image_source import image_sources_of  # noqa: E402
from serve.engine.flags import flag_value  # noqa: E402
from serve.engine.mock import MockEngine  # noqa: E402
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.engine.vision import (EngineVision, Vision, check_gpu, child_env, engine_args, flag_refused, gpu_card_name,  # noqa: E402
                                 gpu_in_play, model_plan, vision_card, vision_env, vision_item)
from serve.models import dialect_for  # noqa: E402
from serve.handler import Server, serve  # noqa: E402
from serve.security import (LOOPBACK_NAMES, allowed_hosts_of, api_key_from_file, api_key_of,  # noqa: E402
                            exposed_without_key, lan_addresses, origins_of)
from serve.router import Router  # noqa: E402
from serve.service import Service, meminfo_mib  # noqa: E402
from serve.engine.progress import load_progress                             # noqa: E402
from serve.util.logbuf import ColorStream, LogBuffer, TeeStream, tail_file  # noqa: E402
from serve.util.loglevel import ERR, WARN, LevelReader                     # noqa: E402
from serve.util.console import LEGEND, tagged  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402


SWAP_START_TRIES = 2      # a swap's load: a second try for VRAM still being released, not a third for clients to wait on


def fail(msg: str) -> None:
    """Print a startup error and exit with status 2."""
    print(f"[server] error: {msg}", file=sys.stderr)
    raise SystemExit(2)


def warn_tight_ram(arena_mib) -> None:
    """Warn at start when less than ~6 GB of RAM is left beside the expert arena (INFO arena_mib)."""
    if not isinstance(arena_mib, int) or arena_mib <= 0:
        return
    try:
        import psutil
        total = psutil.virtual_memory().total
    except Exception:  # noqa: BLE001 - psutil is optional here
        return
    left = total / 2**30 - arena_mib / 1024
    if left < 6:
        print(tagged("warning", f"low RAM: {left:.1f} of {total / 2**30:.0f} GB left after experts"), flush=True)


def grammar_entry(on: bool, cli: list[str], used: list[str]) -> tuple[bool, str] | None:
    """(on, origin) for the startup line when the command line or the config file set grammar; None for the default."""
    names = ("--grammar", "--no-grammar")
    origin = "cli" if any(w in names for w in cli) else "config" if any(w in names for w in used) else ""
    return (on, origin) if origin else None


def url_host(host: str) -> str:
    """Format a bind host for an http:// URL: map wildcard addresses to loopback and bracket IPv6 literals."""
    here = "127.0.0.1" if host in ("0.0.0.0", "", "::") else host
    if ":" in here and not (here.startswith("[") and here.endswith("]")):
        return f"[{here}]"
    return here


def open_when_ready(svc, url, now=False, opener=None):
    """Open the page once, after the first weights load; at once when no load is under way (mock, lazy)."""
    if opener is None:
        import webbrowser
        opener = webbrowser.open
    if now:
        opener(url)
        return
    done, previous = [], svc.on_loaded

    def loaded():
        if previous is not None:
            previous()
        if not done:
            done.append(1)
            opener(url)
    svc.on_loaded = loaded


def model_file_problems(settings) -> list[str]:
    """One plain line for each configured model whose file is missing, a directory or unreadable (the same paths the
    engine is given: relative ones are already resolved against the config file)."""
    out = []
    for i, (m, *_rest) in enumerate(settings):          # the engine a model runs must be there
        if m.engine_bin and not m.mock_engine and not os.path.isfile(m.engine_bin):
            who = f"model '{m.alias}'" if m.alias else (f"models[{i}]" if m.config else "model")
            out.append(f"{who}: engine binary not found: {m.engine_bin}")
    for i, (m, *_rest) in enumerate(settings):
        if not m.model or not m.engine_bin or (m.mock_engine and m.config):
            continue
        if m.config:
            who = f"model '{m.alias}'" if m.alias else f"models[{i}]"
            where = f' (the "model" key in {Path(m.config).name})'
        else:
            who, where = "model", " (--model)"
        if os.path.isdir(m.model):
            why = f"{m.model} is a directory, not a model file"
        elif not os.path.exists(m.model):
            why = f"file not found: {m.model}"
        else:
            try:
                with open(m.model, "rb"):
                    continue
            except OSError as e:
                why = f"can't read {m.model}: {e.strerror or e}"
        out.append(f"{who}: {why}{where}")
    return out


def check_model(a, file_engine: list[str], cli_engine: list[str], used_argv: list[str], known) -> dict:
    """What one configured model's file and flags imply, by the engine's own rules and without loading anything; fail()
    for what stops the start."""
    cfg = {}                                            # what the model file implies
    lines = cfg["start_lines"] = []                     # printed with the model's other lines once all are checked
    try:
        check_gpu(a.gpu)
    except ValueError as e:
        fail(str(e))
    if not a.mock_engine and not (a.model and a.engine_bin):
        fail("the server needs --model and the engine binary: run it as basalt serve --config FILE (or --mock-engine)")
    if (file_engine or cli_engine) and not a.model:
        fail("engine flags need --model")
    pack = bool(a.model) and not (a.mock_engine and a.config)   # the scripted engine of a config file reads no model files
    if pack:
        if not a.engine_bin:
            fail("--model needs --engine-bin BINARY")
        from serve.engine import modelfile
        try:
            check_engine_flags(file_engine, known, f"--config {a.config}")
            check_engine_flags(cli_engine, known, "command line")
        except ValueError as e:
            fail(str(e))
        mode = a.vision
        spec = modelfile.ModelSpec(a.model, alias=a.alias,
                                   vision=False if a.mock_engine or mode == "off" else mode,
                                   engine_words=tuple(file_engine + cli_engine))
        try:
            cfg.update(modelfile.model_config(spec, a.engine_bin))
        except (OSError, ValueError, KeyError) as e:
            fail(f"{a.model}: {e}")
        if not a.mock_engine:
            # the engine's own choice and its own flag rules, printed once here; the engine then sees only this card
            try:
                plan = model_plan(a.engine_bin, a.model, a.gpu, list(spec.engine_words))
            except ValueError as e:
                fail(f"{a.model}: {e}")
            card = vision_card(mode)
            if card is not None:                       # a numbered sidecar card: the engine's sm_120 rule is the
                if gpu_card_name(card) is None:        # engine's; the sidecar is its own build and says whether
                    fail(f"vision: GPU {card} is not found by nvidia-smi")   # the sidecar checks the card itself
            if plan.get("warning"):
                lines.append(f"[server] warning: {plan['warning']}")
            cfg["gpu"] = plan["devices"]
            cfg["spec"] = plan.get("spec")
            cfg["gpu_smi"] = plan["cards"][0]["smi"]
            cfg["args"] += ["--gpu", "0"]              # the engine's own number for it
    for flag in a.skipped:
        lines.append(tagged("engine", f"{flag[2:]} from the top level: this model has no such flag, skipped"))
    cfg["items"] = start_items(file_engine, cli_engine,
                               grammar_entry(a.grammar, sys.argv[1:], used_argv), a.debug) if pack and not a.mock_engine else []
    cfg["items"] = with_spec(cfg["items"], cfg.get("spec"))
    if a.alias and not pack:
        cfg["model_name"] = a.alias
    if not cfg.get("model_name") and a.model:
        cfg["model_name"] = Path(a.model).name
    return cfg


def drop_sidecar_vision(cfg: dict) -> None:
    """Only a sidecar encoder holds VRAM before the first request; `dynamic` encodes inside the engine, which the
    request loads first anyway."""
    if not cfg.get("vision") or cfg["vision"].get("mode") == "dynamic":
        return
    print(tagged("warning", "lazy loading drops a sidecar image encoder, vision off; --vision dynamic stays on"), flush=True)
    del cfg["vision"]


def engine_echo(engine):
    """The tail callback that repeats the engine log's warnings and errors (and the indented lines of an error's
    report) in the server window once the engine is ready; what it wrote while loading is the load bars' business."""
    level = LevelReader()
    in_err_block = False

    def echo_engine_line(text: str, end_pos: int) -> None:
        nonlocal in_err_block
        lvl = level.read(text)
        if lvl == ERR:
            in_err_block = True
            echo = True
        elif in_err_block and text.startswith(("  ", "\t")) and text.strip():
            echo = True
        else:
            in_err_block = False
            echo = lvl == WARN
        if echo and getattr(engine, "known_ctx", 0) > 0 and not engine.loading and end_pos > getattr(engine, "log_ready_pos", 0):
            out = getattr(sys.stdout, "_stream", sys.stdout)
            out.write(text.rstrip() + "\n")
            out.flush()

    return echo_engine_line


def tokenizer_of(files: dict):
    """The model's tokenizer from its files; the byte tokenizer without any."""
    if "vocab.json" not in files:
        return ByteTokenizer()
    import tokenizer as ST
    vocab = json.loads(files["vocab.json"].decode("utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    pre = json.loads(files["tokenizer.json"].decode("utf-8")).get("pre", "qwen35") if "tokenizer.json" in files else "qwen35"
    return ST.Tokenizer(tokens, files["merges.txt"].decode("utf-8").split("\n"), json.loads(files["token_type.json"]), pre=pre)


def print_model(a, cfg: dict, multi: bool, sampling_defaults: dict) -> None:
    shown = [x for x in cfg["items"] if x not in cfg.get("shared_items", ())]
    shown += sampling_items(sampling_defaults) + [x for x in [vision_item(cfg.get("vision"), cfg)] if x]
    print(model_line(cfg["model_name"], cfg.get("name_width", 0), shown), flush=True)
    for line in cfg["start_lines"]:
        print(line, flush=True)
    if a.lazy and not multi:
        print(tagged("model", "unloaded, the first request loads it"), flush=True)
    args = engine_args(cfg)
    folder, mib = flag_value(args, "--conversation-cache-dir"), flag_value(args, "--conversation-cache-disk-mib") or "0"
    if folder and mib != "0" and a.debug:
        print(tagged("disk", f"conversations={folder} disk-mib={mib}"), flush=True)


def more_samplers_of(a, known, sampling_defaults: dict) -> bool:
    """Whether requests may set the further samplers: --more-samplers on, and an engine that has them."""
    if a.more_samplers != "on":
        if more_samplers_on(sampling_defaults):
            fail("--more-samplers is off: a default that sets " + ", ".join(more_samplers_on(sampling_defaults))
                 + " needs --more-samplers on")
        return False
    if known is None or "--more-samplers" not in known:
        print(tagged("warning", "--more-samplers is on but this engine has no --more-samplers; a request that sets "
                     "one is refused"), flush=True)
        return False
    return True


def grammar_of(a, known) -> bool:
    """Whether the engine enforces grammars; a warning for each option that needs it to."""
    if known is not None and "--grammar" in known:
        return True
    if a.grammar:
        print(tagged("warning", "grammar is on but this engine has no --grammar; requests go without one"), flush=True)
    if a.gbnf_grammar == "on":
        print(tagged("warning", "--gbnf-grammar is on but this engine has no --grammar; a grammar request gets a 400"), flush=True)
    return False


def follow_log(engine, log: str | None, logs) -> None:
    """The engine's lines into this process's log, from its log file when it has one."""
    if not log:
        ProcessEngine.stderr_sink = lambda line: logs.add("eng", line)
        return
    print(f"[server] engine log: {log}", flush=True)
    threading.Thread(target=tail_file, args=(logs, log, "eng"),
                     kwargs={"on_line": engine_echo(engine), "skip": lambda line: load_progress(line) is not None}, daemon=True).start()


def build_vision(cfg: dict, env: dict, multi: bool):
    """The model's image input; with several models a numbered sidecar waits for its model's turn too."""
    if not cfg.get("vision"):
        return None
    mode = cfg["vision"].get("mode")
    if mode == "dynamic":
        return EngineVision(cfg["vision"])
    return Vision(cfg["vision"], log=cfg.get("log"), env=vision_env(env, mode), start=not multi)


def build_engine(a, cfg: dict, logs, multi: bool, known, sampling_defaults: dict):
    """The engine, always unloaded (the load itself is the lazy path's, started by the caller instead of by a request), its image
    input, and whether it has a grammar and the further samplers."""
    env = child_env(cfg)
    if a.lazy and not multi:
        drop_sidecar_vision(cfg)
    print_model(a, cfg, multi, sampling_defaults)
    vision = build_vision(cfg, env, multi)
    grammar, more = grammar_of(a, known), more_samplers_of(a, known, sampling_defaults)
    words = grammar_words(known) + (["--more-samplers", "on"] if more else [])
    engine = ProcessEngine(cfg["engine_bin"], engine_args(cfg) + words, log=cfg.get("log"), env=env, lazy=True)
    follow_log(engine, cfg.get("log"), logs)
    if isinstance(vision, EngineVision):
        vision.attach(engine)
    return engine, vision, grammar, more


def build_model(a, cfg: dict, logs, multi: bool, known) -> Service:
    """The Service of one checked model, unloaded."""
    from serve.engine import modelfile
    files = cfg.get("tokenizer")
    if files is None:                                   # the mock engine: a directory, or the byte tokenizer without one
        tdir = Path(a.tokenizer)
        files = {n: (tdir / n).read_bytes() for n in modelfile.TOKENIZER_SECTIONS if (tdir / n).exists()}
    if not a.mock_engine and "vocab.json" not in files:
        fail(f"tokenizer missing: {a.tokenizer}/vocab.json")
    tok = tokenizer_of(files)
    if a.mock_engine:
        sampling_defaults = dict(a.sampling_launch)
        engine = MockEngine(tok, a.script or ["Thinking about it.</think>\n\nHello from the mock engine."], batch=a.parallel or 0)
        vision, grammar, more = None, True, a.more_samplers == "on"
    else:
        sampling_defaults = {**sampling_defaults_from_config(cfg), **a.sampling_launch}
        engine, vision, grammar, more = build_engine(a, cfg, logs, multi, known, sampling_defaults)
    # the model's exported template, else the bundled one
    dialect = dialect_for(cfg.get("arch"))
    template = files["chat_template.jinja"].decode("utf-8") if "chat_template.jinja" in files else \
        (ROOT / "serve/chat_template.jinja").read_text(encoding="utf-8")
    svc = Service(engine, tok, dialect.template(template),
                  model_name=cfg.get("model_name", "basalt"), vision=vision,
                  sampling_defaults=sampling_defaults, fit_max_tokens=a.fit_max_tokens, grammar=a.grammar,
                  grammar_engine=grammar, dialect=dialect, video_max_tokens=a.video_max_tokens,
                  more_samplers=more, gbnf_grammar=a.gbnf_grammar == "on")
    svc.logs = logs
    svc.idle_unload_s = a.idle_unload or 0
    svc.idle_sleep_s = a.idle_sleep or 0
    svc.min_free_vram_mib = a.min_free_vram_mib or 0
    svc.reasoning_budget_tokens = a.reasoning_budget_tokens or 0
    svc.answer_room = a.answer_room
    svc.reasoning_effort = a.reasoning_effort
    svc.thinking_loop_tokens = a.thinking_loop_tokens
    svc.cost_input_per_million = a.cost_in
    svc.cost_output_per_million = a.cost_out
    svc.cost_cache_write_per_million = a.cost_cache_write
    svc.cost_cache_hit_per_million = a.cost_cache_hit
    svc.gpu_index = gpu_in_play(cfg)   # the card /metrics reads
    if multi:
        svc.start_tries = SWAP_START_TRIES
    return svc


def check_models(services: list[Service]) -> None:
    """Refuse model names that answer for two entries, and one conversation folder shared by two: each model's chats keep
    their own budget."""
    seen: dict[str, Service] = {}
    folders: dict[str, str] = {}
    for svc in services:
        for name in svc.served_names():
            if seen.setdefault(name, svc) is not svc:
                fail(f"--config: {name!r} names two models: give each its own alias")
        args = getattr(svc.engine, "spawn", (None, []))[1]
        where = flag_value(args, "--conversation-cache-dir")
        if where and (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" and \
                folders.setdefault(where, svc.model) != svc.model:
            fail(f"--config: {svc.model} and {folders[where]} share the conversation folder {where}: give each its own")


RAM_FLOOR_BEAT_MIB = 1024    # kept free above the engines' own RAM reserve while models are parked
RAM_RESERVE_DEFAULT_MIB = 2048


def model_cache_plan(a, services: list[Service]) -> tuple[int, int]:
    """The model cache's budget and RAM floor in MiB, from the options and the models' own `ram-reserve-mib`; (0, 0) when
    off. The floor is the highest reserve of any model and a margin, so the cache ends a parked model before the
    engines' own RAM guard acts. A setting that cannot work stops the start."""
    if a.model_cache_mib < 0:
        fail(f"--model-cache-mib {a.model_cache_mib} must be 0 (off) or more")
    if not a.model_cache_mib:
        return 0, 0
    if len(services) < 2:
        fail("--model-cache-mib parks a model when the router switches to another: it needs two or more models in --config")
    if a.mock_engine:
        fail("--model-cache-mib needs the engine, not --mock-engine")
    if not suspend.available():
        fail("--model-cache-mib needs the driver's process suspend, which is Linux only: it parks a model as an engine "
             "asleep in RAM (idle-sleep uses the same)")
    reserve = max(int(flag_value(getattr(s.engine, "spawn", (None, []))[1], "--ram-reserve-mib") or RAM_RESERVE_DEFAULT_MIB)
                  for s in services)
    floor, total = reserve + RAM_FLOOR_BEAT_MIB, meminfo_mib("MemTotal")
    if total is not None and a.model_cache_mib > total - floor:
        fail(f"--model-cache-mib {a.model_cache_mib} is more than this machine can park: {total} MiB of RAM, "
             f"{floor} MiB of it kept free (ram-reserve-mib {reserve})")
    print(tagged("parking", f"up to {a.model_cache_mib} MiB of switched-away models, least recently used out first; "
                            f"ends one when RAM available drops under {floor} MiB"), flush=True)
    return a.model_cache_mib, floor


def read_settings() -> list:
    ap = build_parser()
    try:
        return model_settings(ap, sys.argv[1:], lambda engine, path, group: bool(engine) and flag_refused(engine, path, group))
    except ValueError as e:
        fail(f"--config: {e}")


def check_port(a) -> None:
    """Fails now if the port is taken, not after the models are read."""
    try:
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        fail(f"port {a.port} is in use (--port N)")


def image_sources_from(a, settings):
    if (a.image_url_host or a.image_dir) and not a.mock_engine and all(m[0].vision == "off" for m in settings):
        fail("--image-url-host and --image-dir need --vision (image input is off)")
    try:
        return image_sources_of(a.image_url_host, a.image_dir, a.image_remote_only)
    except ValueError as e:
        fail(str(e))


def print_image_sources(a, sources) -> None:
    if sources.url_hosts or sources.dirs or sources.remote_only:
        print(tagged("images", f"from other machines{' and this one' if sources.remote_only else ''}: "
                               f"url-hosts={','.join(a.image_url_host) or '-'} "
                               f"dirs={','.join(sources.dirs) or '-'}"), flush=True)


def share_items(cfgs: list[dict], settings) -> bool:
    """The settings every model has go on one line, and each model's own line leaves them out. True when that line says the idle
    sleep of all of them."""
    shared = [x for x in cfgs[0].get("items", []) if all(x in c.get("items", []) for c in cfgs[1:])] if len(cfgs) > 1 else []
    line, shared_sleep = shared_line(shared, [m[0].idle_sleep for m in settings])
    if line:
        print(tagged("engine", line), flush=True)
    width = max(len(c.get("model_name") or "") for c in cfgs) + 1
    for c in cfgs:
        c["shared_items"], c["name_width"] = shared, width
    return shared_sleep


def api_key_from(a, used_argv: list[str]) -> str | None:
    """The key requests must carry. An empty one would silently turn the check off, so it stops the start."""
    if any(x == "--api-key" and i + 1 < len(used_argv) and not used_argv[i + 1].strip() or x.strip() == "--api-key="
           for i, x in enumerate(used_argv)):
        fail("--api-key is empty (give a key, or leave it out)")
    if a.api_key_file and a.api_key:
        fail("give --api-key or --api-key-file, not both")
    try:
        key = api_key_from_file(a.api_key_file) if a.api_key_file else a.api_key
    except ValueError as e:
        fail(str(e))
    try:
        return api_key_of(key)
    except ValueError as e:
        fail(f"{e}: give a key, or leave --api-key out")


def set_access(svc: Service, a, used_argv: list[str]) -> None:
    """Who may ask, and how much a request may carry."""
    if a.max_payload_mib < 1:
        fail(f"--max-payload-mib {a.max_payload_mib} must be at least 1")
    svc.max_payload = a.max_payload_mib << 20
    svc.api_key = api_key_from(a, used_argv)
    try:
        svc.cors_origins = origins_of(a.cors_origin, "--cors-origin", wildcard=True)
        svc.allowed_hosts = allowed_hosts_of(a.allowed_host)
    except (ValueError, SystemExit) as e:
        fail(str(e).removeprefix("[server] error: "))
    if svc.allowed_hosts:
        print(tagged("warning", "Host check off, any name is accepted (--allowed-host *)") if "*" in svc.allowed_hosts
              else tagged("hosts", ",".join(svc.allowed_hosts)), flush=True)
    if svc.cors_origins:
        print(tagged("cors", ",".join(svc.cors_origins)), flush=True)
        if "*" in svc.cors_origins and not svc.api_key:
            print(tagged("warning", "any web page can use the model (--api-key KEY)"), flush=True)


def open_totals(services: list[Service], a) -> None:
    """Each model's lifetime counters, from its own file."""
    from serve.totals import totals_path_of, totals_path_for_model, totals_reset_file
    base = totals_path_of(a.totals_file, a.config)
    owner: dict[str, str] = {}
    for s in services if base else ():
        path = totals_path_for_model(base, s.model) if len(services) > 1 else base
        if owner.setdefault(path, s.model) != s.model:
            raise SystemExit(f"error: models {owner[path]!r} and {s.model!r} would share the totals file {path}; "
                             "rename one of them")
        prev = totals_reset_file(path) if a.totals_reset else None
        if prev:
            print(tagged("totals", f"reset {s.model}, previous saved to {prev}"), flush=True)
        s.totals_path = path
        s.load_totals(getattr(a, "pricing_cli", set()))


def announcer(s: Service, m, multi: bool):
    """What is printed after every load of the weights: the slot table and the video state once, then the weights line (no URL)."""
    said: set[str] = set()

    def first(what: str) -> bool:
        new = what not in said
        said.add(what)
        return new

    def announce():
        engine = s.engine
        if first("load"):
            if not m.mock_engine:
                warn_tight_ram(engine.info.get("arena_mib"))
            if getattr(engine, "batch", 0):
                print(tagged("slots", slots_text(engine.batch, engine.max_context, m.kv_pool) + ", others queue"), flush=True)
        print(tagged("weights", f"loaded{f' {s.model}' if multi else ''}, ctx={engine.max_context} "
                                f"images={'on' if s.vision else 'off'}"), flush=True)
        # with image input on, whether video works too: the encoder's own word (FFmpeg found or not)
        video = s.vision.video_state() if s.vision is not None and hasattr(s.vision, "video_state") else None
        if video and first("video"):
            state, _, why = video.partition(" ")
            print(tagged("video", f"{state}, {why}" if s.dialect.video_pad else "off, this model reads no video"), flush=True)
    return announce


def print_addresses(a, api_key: str | None) -> None:
    """The one place the addresses and the APIs are printed: the server listens before the model loads."""
    here = url_host(a.host)
    print(tagged("ready", f"http://{here}:{a.port}/v1  openai+anthropic  stats http://{here}:{a.port}/"
                 + (" api-key=on" if api_key else "")), flush=True)
    if a.host in LOOPBACK_NAMES:
        return
    ips = lan_addresses()                               # it is reachable from other devices
    for ip in ips:
        print(tagged("network", f"http://{url_host(ip)}:{a.port}/v1"), flush=True)
    if not ips:
        print(tagged("network", f"port={a.port}"), flush=True)
    if exposed_without_key(a.host, api_key):
        print(tagged("warning", "no api key, open to the network (--api-key KEY)"), flush=True)


def start_models(a, router, services: list[Service]) -> None:
    if a.mock_engine:
        for s in services:
            s.on_loaded()
    elif a.lazy:
        return
    elif len(services) > 1:
        router.preload(router.front)                    # the first entry; a failed load leaves the others servable
    else:
        router.front.start_load()                       # the page and the API are up; requests wait for the load


def stop_all(router, httpd, services: list[Service]) -> None:
    closers = [router.stop, httpd.shutdown]
    for s in services:
        closers += [getattr(s.engine, "close", None), s.vision.close if s.vision else None]
    for close in filter(None, closers):
        try:
            close()
        except KeyboardInterrupt:                       # second Ctrl+C: do not wait for the engine
            for s in services:
                if getattr(s.engine, "proc", None):
                    s.engine.proc.kill()


def run_until_stopped(svc: Service) -> int:
    """Waits for Ctrl+C or SIGTERM, or for the start-up load to fail; the exit code."""
    def on_sigterm(signum, frame):      # Ctrl+C's path (QUIT to the engine), so a container stop does not orphan it
        signal.signal(signal.SIGTERM, signal.SIG_IGN)   # one stop: a later TERM must not cut the engine's QUIT short
        raise KeyboardInterrupt
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
    except (ValueError, OSError, AttributeError):       # not the main thread
        pass
    try:
        while svc.boot_error is None:
            time.sleep(1)                               # a timed wait keeps Ctrl+C deliverable
        time.sleep(2)                                   # requests waiting on the load get the error
        return 1
    except KeyboardInterrupt:
        print("[server] stopping (Ctrl+C again to force)", flush=True)
        return 0


def main() -> int:
    settings = read_settings()
    a, used_argv = settings[0][:2]                      # the options every model shares read the same in each
    multi = len(settings) > 1
    service.DEBUG, engine_process.REQUEST_LINES = a.debug, a.request_lines
    logs = LogBuffer()                                  # this process's and the engine's output
    sys.stdout, sys.stderr = (TeeStream(ColorStream.wrap(sys.stdout), logs, "srv"),
                              TeeStream(ColorStream.wrap(sys.stderr), logs, "srv"))
    print(tagged("legend", LEGEND), flush=True)          # first line, so the key precedes every value
    problems = model_file_problems(settings)
    for line in problems:
        print(f"[server] error: {line}", file=sys.stderr)
    if problems:
        return 2
    known_of = functools.cache(lambda engine: engine_flags_of(engine) if engine else None)  # each model's engine has its own flags
    cfgs = [check_model(m, file_engine, cli_engine, used, known_of(m.engine_bin)) for m, used, file_engine, cli_engine in settings]
    image_sources = image_sources_from(a, settings)
    check_port(a)
    shared_sleep = share_items(cfgs, settings)
    services = [build_model(m[0], cfg, logs, multi, known_of(m[0].engine_bin)) for m, cfg in zip(settings, cfgs)]
    check_models(services)
    router = Router(services, *model_cache_plan(a, services))
    svc = router.front
    svc.image_sources = image_sources
    print_image_sources(a, image_sources)
    set_access(svc, a, used_argv)
    open_totals(services, a)
    httpd = serve(router, host=a.host, port=a.port)
    if router.cache is not None:
        router.start_guard()
    for s, m in zip(services, (x[0] for x in settings)):
        s.start_idle_unload(unloader=lambda idle_for=None, s=s: router.unload(s, idle_for=idle_for))
        s.start_idle_sleep(announce=not shared_sleep, name=s.model if multi else None)
        s.on_loaded = announcer(s, m, multi)
    print_addresses(a, svc.api_key)
    start_models(a, router, services)
    if a.open:
        open_when_ready(svc, f"http://{url_host(a.host)}:{a.port}/", now=bool(a.mock_engine or a.lazy))
    rc = run_until_stopped(svc)
    stop_all(router, httpd, services)
    print("[server] stopped", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
