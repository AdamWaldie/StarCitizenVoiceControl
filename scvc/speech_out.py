"""Text to speech on one worker thread, so speaking never blocks anything else.

Backends: ``sapi`` (Windows built-in voice through pyttsx3; no model download),
``piper`` (local neural voice, optional), ``print`` (console only), ``none``.
"""

from __future__ import annotations

import logging
import queue
import threading

log = logging.getLogger(__name__)


class Speaker:
    def __init__(self, backend: str = "sapi", rate: int = 190, piper_model: str = ""):
        self.backend = backend
        self._rate = rate
        self._piper_model = piper_model
        self._q: queue.Queue[str | None] = queue.Queue()
        self.last = ""
        self._thread = threading.Thread(target=self._run, name="scvc-tts", daemon=True)
        self._thread.start()

    def say(self, text: str, interrupt: bool = False) -> None:
        if not text:
            return
        if interrupt:  # newest answer wins over stale queued ones
            while not self._q.empty():
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    break
        self.last = text
        self._q.put(text)

    def tone(self) -> None:
        """Short acknowledgement beep (Windows only; silent elsewhere)."""
        try:
            import winsound
            winsound.Beep(880, 60)
        except Exception:
            pass

    def close(self) -> None:
        self._q.put(None)

    # ------------------------------------------------------------------------
    def _run(self) -> None:
        speak = self._make_backend()
        while True:
            text = self._q.get()
            if text is None:
                return
            print(f"  >> {text}", flush=True)
            try:
                speak(text)
            except Exception as e:
                log.warning("tts failed: %s", e)

    def _make_backend(self):
        if self.backend == "sapi":
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", self._rate)

                def speak(text):
                    engine.say(text)
                    engine.runAndWait()
                return speak
            except Exception as e:
                log.warning("SAPI voice unavailable (%s); printing instead", e)
        elif self.backend == "piper":
            try:
                return _piper(self._piper_model)
            except Exception as e:
                log.warning("Piper voice unavailable (%s); printing instead", e)
        return lambda text: None  # print/none: the worker already printed it


def _piper(model_path: str):
    import numpy as np
    import sounddevice as sd
    from piper import PiperVoice

    if not model_path:
        raise ValueError("set piper_model to a .onnx voice file")
    voice = PiperVoice.load(model_path)

    def speak(text):
        chunks = list(voice.synthesize(text))
        if not chunks:
            return
        audio = np.concatenate([c.audio_int16_array for c in chunks])
        sd.play(audio, chunks[0].sample_rate, blocking=True)
    return speak
