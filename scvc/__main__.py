"""Command line entry point: ``python -m scvc``."""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="scvc", description="Local voice control for Star Citizen telemetry")
    ap.add_argument("-c", "--config", help="config TOML (default: ./config.toml or %%APPDATA%%/scvc/config.toml)")
    ap.add_argument("--text", action="store_true", help="type commands instead of speaking (no mic or STT needed)")
    ap.add_argument("--mock", action="store_true", help="start a built-in fake game to try it without Star Citizen")
    ap.add_argument("--dry-run", action="store_true", help="understand and answer, but never send game actions")
    ap.add_argument("--list-actions", action="store_true", help="show the game's triggerable actions and exit")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "huggingface_hub", "faster_whisper", "comtypes"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    log = logging.getLogger("scvc")

    from . import config
    from .intents import IntentEngine, make_embedder
    from .telemetry import TelemetryClient

    cfg = config.load(a.config)
    if a.dry_run:
        cfg.dry_run = True

    if a.mock:
        from .mock_server import serve
        _server, _game, port = serve(0, "mock")
        cfg.host, cfg.port, cfg.passphrase = "127.0.0.1", port, "mock"
        log.info("mock game running on port %d", port)
    elif not cfg.passphrase:
        log.error("No passphrase. Copy it from the game (Options > Comms, FOIP, VR & Head Tracking > "
                  "Game Telemetry Passphrase) into config.toml, or set SCVC_PASSPHRASE.")
        return 2

    callouts = None
    speaker = None
    if not a.list_actions:
        from .speech_out import Speaker
        speaker = Speaker("print" if a.text and cfg.tts == "sapi" and sys.platform != "win32" else cfg.tts,
                          cfg.tts_rate, cfg.piper_model)
        if cfg.callouts:
            from .callouts import Callouts
            callouts = Callouts(speaker.say, cfg.callout_list)

    client = TelemetryClient(cfg.host, cfg.port, cfg.passphrase,
                             on_frame=callouts.on_frame if callouts else None)

    if a.list_actions:
        return _list_actions(client)

    t0 = time.perf_counter()
    engine = IntentEngine.load(embedder=make_embedder(cfg.embedder), threshold=cfg.threshold)
    if cfg.intents_file:
        extra = IntentEngine.load(cfg.intents_file, embedder=engine.embedder)
        merged = {**engine.intents, **extra.intents}
        engine = IntentEngine(list(merged.values()), embedder=engine.embedder, threshold=cfg.threshold)
    engine.strict = cfg.strict
    if cfg.coverage:
        engine.add_coverage()
    log.info("%d intents ready in %.1fs (%s)", len(engine.intents), time.perf_counter() - t0,
             type(engine.embedder).__name__)

    continuous = cfg.stream == "continuous" or (cfg.stream == "auto" and cfg.callouts)
    if continuous:
        client.start()
        deadline = time.monotonic() + 3
        while client.latest is None and client.last_error is None and time.monotonic() < deadline:
            time.sleep(0.05)
    else:
        client.snapshot()
    if client.latest is None:
        log.warning("no telemetry yet (%s); will keep retrying", client.last_error or "waiting for game")
    else:
        log.info("telemetry OK (%s)", "continuous stream" if continuous else "one frame per command")
    from .service import VoiceService
    svc = VoiceService(engine, client, speaker, ack=cfg.ack, dry_run=cfg.dry_run,
                       confirm_seconds=cfg.confirm_seconds, on_demand=not continuous)
    if cfg.coverage and client.latest is not None:
        svc.sync_actions()
    if cfg.dry_run:
        log.info("dry run: game actions will NOT be sent")

    try:
        if a.text:
            return _text_loop(svc)
        return _voice_loop(svc, cfg, log)
    finally:
        client.stop()
        speaker.close()


def _text_loop(svc) -> int:
    print("Type a command (empty line or Ctrl+C to quit).")
    try:
        while True:
            line = input("you> ").strip()
            if not line:
                return 0
            svc.handle_text(line)
            time.sleep(0.05)  # let the speaker thread print before the next prompt
    except (EOFError, KeyboardInterrupt):
        return 0


def _voice_loop(svc, cfg, log) -> int:
    from .speech_in import PushToTalk, make_transcriber

    stt = make_transcriber(cfg.stt_engine, cfg.stt_model, cfg.stt_threads, cfg.parakeet_model_dir)
    busy = threading.Lock()

    def on_audio(audio):
        if not busy.acquire(blocking=False):
            return  # previous utterance still being handled
        try:
            t = time.perf_counter()
            text = stt(audio)
            log.info("transcribed %.1fs of audio in %.2fs: %r", len(audio) / 16000,
                     time.perf_counter() - t, text)
            if text:
                svc.handle_text(text)
        finally:
            busy.release()

    ptt = PushToTalk(on_audio, key=cfg.ptt_key, joystick=cfg.ptt_joystick,
                     joystick_button=cfg.ptt_joystick_button, device=cfg.mic_device)
    ptt.start()
    log.info("ready: hold %s and speak. Ctrl+C to quit.", cfg.ptt_key)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    while not stop.wait(0.5):
        pass
    return 0


def _list_actions(client) -> int:
    from .intents import IntentEngine, NgramEmbedder
    actions = client.list_actions()
    if not actions:
        print(f"Could not list actions: {client.last_error}")
        return 1
    eng = IntentEngine.load(embedder=NgramEmbedder())
    curated = eng.all_actions()
    eng.add_coverage({n: {"category": a.category, "holdable": a.holdable} for n, a in actions.items()})
    mapped = eng.all_actions()
    by_cat: dict[str, list] = {}
    for a in actions.values():
        by_cat.setdefault(a.category, []).append(a)
    for cat in sorted(by_cat):
        print(f"\n[{cat}]")
        for a in sorted(by_cat[cat], key=lambda x: x.action_name):
            kind = "voice " if a.action_name in curated else "auto  " if a.action_name in mapped else "      "
            flags = kind + ("hold" if a.holdable else "")
            print(f"  {flags:10s} {a.action_name}")
    print("\nvoice = hand-written intent, auto = generated from the action name")
    missing = curated - set(actions)
    if missing:
        print("\nIn intents.toml but not offered by this game build:", ", ".join(sorted(missing)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
