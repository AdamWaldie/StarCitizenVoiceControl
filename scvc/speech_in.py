"""Push-to-talk capture and local speech-to-text.

Nothing runs while the talk key is up: the microphone stream is opened on
press and closed on release, and Whisper runs once per utterance on release.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np

log = logging.getLogger(__name__)

RATE = 16_000
MIN_SECONDS = 0.25
MAX_SECONDS = 12.0

# Biases Whisper toward ship vocabulary it would otherwise mishear.
VOCAB = ("Star Citizen ship computer. Landing gear, VTOL, decoupled, coupled, SCM, NAV, "
         "quantum drive, quantum fuel, hydrogen, shields, gimbals, mobiGlas, starmap, ATC, "
         "ping, hail, ESP, G-safe, speed limiter, proximity assist, crimestat, aUEC, sitrep, "
         "IFCS, cruise control, pips, gimbal, salvage, tractor beam, armistice, emote.")


class Transcriber:
    """faster-whisper, int8 on CPU with few threads so the game keeps its cores.

    ``tiny.en`` is the default: in a benchmark of 16 noisy spoken commands it got
    every intent right at ~0.29 s, while ``base.en`` took ~0.66 s and misheard
    two. The vocabulary prompt is what makes the small model work for ship terms.
    """

    def __init__(self, model: str = "tiny.en", threads: int = 2):
        from faster_whisper import WhisperModel
        t = time.perf_counter()
        self._m = WhisperModel(model, device="cpu", compute_type="int8", cpu_threads=threads)
        log.info("speech model %s loaded in %.1fs", model, time.perf_counter() - t)

    def __call__(self, audio: np.ndarray) -> str:
        segments, _ = self._m.transcribe(
            audio, language="en", beam_size=1, best_of=1, temperature=0.0,
            initial_prompt=VOCAB, condition_on_previous_text=False,
            without_timestamps=True, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()


class ParakeetTranscriber:
    """NVIDIA Parakeet TDT 0.6B (int8) through sherpa-onnx: as accurate as Whisper
    with the vocabulary prompt in the benchmark and ~25 % faster, but a 630 MB
    model and much more memory. Optional: ``stt_engine = "parakeet"``."""

    def __init__(self, model_dir: str, threads: int = 2):
        import sherpa_onnx
        from pathlib import Path
        d = Path(model_dir)
        if not (d / "tokens.txt").is_file():
            raise FileNotFoundError(
                f"{d}: download sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8 from the sherpa-onnx "
                "asr-models releases and set parakeet_model_dir to its folder")
        t = time.perf_counter()
        self._rec = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(d / "encoder.int8.onnx"), decoder=str(d / "decoder.int8.onnx"),
            joiner=str(d / "joiner.int8.onnx"), tokens=str(d / "tokens.txt"),
            num_threads=threads, model_type="nemo_transducer")
        log.info("parakeet loaded in %.1fs", time.perf_counter() - t)

    def __call__(self, audio: np.ndarray) -> str:
        s = self._rec.create_stream()
        s.accept_waveform(RATE, audio)
        self._rec.decode_stream(s)
        return s.result.text.strip()


def make_transcriber(engine: str, model: str, threads: int, parakeet_dir: str = ""):
    if engine == "parakeet":
        return ParakeetTranscriber(parakeet_dir, threads)
    return Transcriber(model, threads)


class PushToTalk:
    """Records while the talk key/button is held, then hands the audio to ``on_audio``."""

    def __init__(self, on_audio: Callable[[np.ndarray], None], key: str = "scroll_lock",
                 joystick: int = -1, joystick_button: int = 0, device=None,
                 on_start: Callable[[], None] | None = None):
        self._on_audio = on_audio
        self._on_start = on_start
        self._device = device
        self._key = key
        self._joy = (joystick, joystick_button)
        self._chunks: list[np.ndarray] = []
        self._stream = None
        self._held = False
        self._lock = threading.Lock()

    # -- recording --------------------------------------------------------------
    def press(self) -> None:
        import sounddevice as sd
        with self._lock:
            if self._held:
                return
            self._held = True
            self._chunks = []
            self._started = time.monotonic()
            self._stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                          device=self._device, callback=self._cb)
            self._stream.start()
        if self._on_start:
            self._on_start()

    def release(self) -> None:
        with self._lock:
            if not self._held:
                return
            self._held = False
            stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        if not self._chunks:
            return
        audio = np.concatenate(self._chunks)[:, 0]
        if len(audio) < RATE * MIN_SECONDS:
            return
        threading.Thread(target=self._on_audio, args=(audio[: int(RATE * MAX_SECONDS)],),
                         name="scvc-stt", daemon=True).start()

    def _cb(self, indata, frames, t, status) -> None:
        self._chunks.append(indata.copy())

    # -- inputs -----------------------------------------------------------------
    def start(self) -> None:
        self._start_keyboard()
        if self._joy[0] >= 0:
            threading.Thread(target=self._joystick_loop, name="scvc-joystick", daemon=True).start()

    def _start_keyboard(self) -> None:
        if not self._key:
            return
        from pynput import keyboard
        target = parse_key(self._key, keyboard)

        def match(k) -> bool:
            if isinstance(target, keyboard.KeyCode) and isinstance(k, keyboard.KeyCode):
                return (k.char or "").lower() == (target.char or "").lower() or \
                    (target.vk is not None and k.vk == target.vk)
            return k == target

        keyboard.Listener(on_press=lambda k: match(k) and self.press(),
                          on_release=lambda k: match(k) and self.release(),
                          daemon=True).start()
        log.info("push-to-talk key: %s", self._key)

    def _joystick_loop(self) -> None:
        import os
        os.environ.setdefault("SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", "1")
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        import pygame
        pygame.init()
        pygame.joystick.init()
        idx, button = self._joy
        if idx >= pygame.joystick.get_count():
            log.warning("joystick %d not found (%d connected)", idx, pygame.joystick.get_count())
            return
        js = pygame.joystick.Joystick(idx)
        log.info("push-to-talk button: %s button %d", js.get_name(), button)
        was = False
        while True:  # 50 Hz poll of one button: negligible
            pygame.event.pump()
            now = bool(js.get_button(button))
            if now and not was:
                self.press()
            elif was and not now:
                self.release()
            was = now
            time.sleep(0.02)


def parse_key(name: str, keyboard):
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name.lower())
    try:
        return getattr(keyboard.Key, name.lower())
    except AttributeError:
        raise ValueError(f"unknown push-to-talk key {name!r}; use e.g. scroll_lock, f13, "
                         "ctrl_r, alt_gr, or a single character") from None
