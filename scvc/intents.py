"""Intent engine: free speech -> one resolved command or readout.

Matching is by meaning. Every example phrase in intents.toml is embedded once
at startup with a static embedding model (model2vec ``potion-base-8M``: a
token lookup table, no neural network at inference, about 0.1 ms per
utterance). An utterance goes to the intent with the nearest example.

Static embeddings blur opposites ("lights on" ~ "lights off"), so on/off is
decided separately from a small closed list of polarity words, and the live
telemetry state is used to turn "toggle" into a definite action and to answer
"already down" instead of sending a pointless command.

If model2vec is unavailable, a character n-gram embedder is used instead: it
still tolerates paraphrase and speech-to-text typos, but understands less.
"""

from __future__ import annotations

import logging
import re
import tomllib
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import readouts

log = logging.getLogger(__name__)

DEFAULT_INTENTS = Path(__file__).with_name("intents.toml")

# Never sent, whatever the intents file says.
BLOCKED_ACTIONS = {"v_self_destruct"}

_ON = {"on", "up", "enable", "enabled", "activate", "engage", "start", "arm", "hot", "raise",
       "deploy", "extend", "open", "lock", "lower"}
_OFF = {"off", "down", "disable", "disabled", "deactivate", "disengage", "kill", "cut", "shut",
        "stop", "cold", "drop", "retract", "close", "unlock", "remove", "lose"}
_TOGGLE = {"toggle", "flip", "switch", "cycle"}
_ON_PHRASES = ("power up", "turn on", "switch on", "spin up", "light up", "fire up")
_OFF_PHRASES = ("power down", "turn off", "switch off", "shut down", "spin down", "shut off")
_QUESTION_START = {"is", "are", "am", "what", "whats", "what's", "how", "hows", "how's",
                   "do", "does", "did", "where", "which", "when", "can", "have", "has"}
_FILLER = re.compile(r"\b(please|computer|ship|hey|ok|okay|uh|um|could you|can you|would you)\b")


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- embedders --
class NgramEmbedder:
    """Dependency-free fallback: hashed character 3/4-grams + words, L2 normalised."""

    dim = 4096

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, t in enumerate(texts):
            t = f" {normalize(t)} "
            feats = [t[i:i + n] for n in (3, 4) for i in range(len(t) - n + 1)]
            feats += [f"w:{w}" for w in t.split()] * 2
            for ft in feats:
                out[row, zlib.crc32(ft.encode()) % self.dim] += 1.0
        return _l2(out)


class Model2VecEmbedder:
    def __init__(self, model: str = "minishlab/potion-base-8M"):
        from model2vec import StaticModel  # imported lazily: optional dependency
        try:  # use the local cache without a network round-trip when we can
            from huggingface_hub import snapshot_download
            model = snapshot_download(model, local_files_only=True)
        except Exception:
            pass  # not cached yet: from_pretrained downloads it once (~30 MB)
        self._m = StaticModel.from_pretrained(model)

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(np.asarray(self._m.encode(texts), dtype=np.float32))


class HybridEmbedder:
    """Semantic vectors + character n-grams side by side.

    The n-gram half makes the match robust to transcription slips
    ("mobi glass", "gimbles") that a word-level model can't see through.
    """

    def __init__(self, semantic, ngram_weight: float = 0.35):
        self._a, self._b, self._w = semantic, NgramEmbedder(), ngram_weight

    def encode(self, texts: list[str]) -> np.ndarray:
        a = self._a.encode(texts) * np.sqrt(1 - self._w)
        b = self._b.encode(texts) * np.sqrt(self._w)
        return np.hstack([a, b])


def _l2(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


def make_embedder(name: str = "auto"):
    if name in ("auto", "model2vec"):
        try:
            return HybridEmbedder(Model2VecEmbedder())
        except Exception as e:  # missing package or offline first run
            if name == "model2vec":
                raise
            log.warning("model2vec unavailable (%s); using n-gram matcher", e)
    return NgramEmbedder()


# ------------------------------------------------------------------- model --
@dataclass
class Intent:
    id: str
    kind: str
    examples: list[str]
    on: str | None = None
    off: str | None = None
    toggle: str | None = None
    action: str | None = None
    state: str | None = None
    hold_ms: int | None = None
    confirm: bool = False
    say: str = ""
    on_say: str = ""
    off_say: str = ""
    on_words: set[str] = field(default_factory=set)
    off_words: set[str] = field(default_factory=set)
    field: str | None = None      # catalog field id, for kind = "field" readouts
    bias: float = 0.0             # added to the score; generated intents are < 0
    generated: bool = False

    def actions(self) -> set[str]:
        return {a for a in (self.on, self.off, self.toggle, self.action) if a}


@dataclass
class Result:
    """What the service should do with one utterance."""
    kind: str                 # action | speak | confirm_needed | confirm | cancel | repeat | unknown
    intent: str | None = None
    action: str | None = None
    hold_ms: int | None = None
    speech: str = ""          # what to say (after a successful action, for actions)
    score: float = 0.0


class IntentEngine:
    def __init__(self, intents: list[Intent], embedder=None, threshold: float = 0.45):
        self.embedder = embedder or NgramEmbedder()
        self.threshold = threshold
        self._index(intents)

    def _index(self, intents: list[Intent]) -> None:
        self.intents = {i.id: i for i in intents}
        self._labels: list[str] = []
        texts: list[str] = []
        for it in self.intents.values():
            for ex in it.examples:
                self._labels.append(it.id)
                texts.append(normalize(ex))
        self._matrix = self.embedder.encode(texts)
        self._bias = np.array([self.intents[l].bias for l in self._labels], dtype=np.float32)

    def add_coverage(self, actions: dict[str, dict] | None = None) -> int:
        """(Re)generate intents for every catalog field and game action not
        hand-written. ``actions`` is the live game list; None = bundled baseline.
        Returns how many intents were generated."""
        from .coverage import generate
        curated = [i for i in self.intents.values() if not i.generated]
        gen = generate(curated, actions)
        for g in gen:
            g.generated = True
        self._index(curated + gen)
        return len(gen)

    @classmethod
    def load(cls, path: Path | str = DEFAULT_INTENTS, embedder=None, **kw) -> "IntentEngine":
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
        intents = []
        for raw in data.get("intent", []):
            raw = dict(raw)
            raw["on_words"] = set(raw.get("on_words", []))
            raw["off_words"] = set(raw.get("off_words", []))
            it = Intent(**raw)
            if it.actions() & BLOCKED_ACTIONS:
                log.warning("intent %s uses a blocked action; skipped", it.id)
                continue
            intents.append(it)
        return cls(intents, embedder=embedder, **kw)

    # -- classification ------------------------------------------------------
    def rank(self, text: str, top: int = 3) -> list[tuple[str, float]]:
        """Best intents for ``text`` as (id, cosine), highest first."""
        q = self.embedder.encode([normalize(text)])[0]
        sims = self._matrix @ q + self._bias
        best: dict[str, float] = {}
        for label, s in zip(self._labels, sims):
            if s > best.get(label, -1.0):
                best[label] = float(s)
        return sorted(best.items(), key=lambda kv: -kv[1])[:top]

    def parse(self, text: str, frame=None) -> Result:
        norm = normalize(text)
        if not norm:
            return Result("unknown")
        cleaned = _FILLER.sub(" ", norm).strip() or norm
        ranked = self.rank(cleaned, top=5)
        intent_id, score = ranked[0]
        question = _is_question(norm)

        # Questions prefer readouts/devices; commands prefer things that act.
        if len(ranked) > 1:
            for cand, s in ranked[1:]:
                kind = self.intents[cand].kind
                top_kind = self.intents[intent_id].kind
                if score - s > 0.06:
                    break
                if question and top_kind == "action" and kind in ("query", "field", "device"):
                    intent_id, score = cand, s
                    break
                if not question and top_kind in ("query", "field") and kind in ("device", "action") \
                        and _polarity(norm, self.intents[cand]) is not None:
                    intent_id, score = cand, s
                    break

        if score < self.threshold:
            return Result("unknown", score=score, speech="Say again?")
        it = self.intents[intent_id]
        log.debug("%r -> %s (%.2f) %s", text, it.id, score, ranked[:3])

        if it.kind == "meta":
            return Result(it.id if it.id != "help" else "speak", intent=it.id, score=score,
                          speech=HELP if it.id == "help" else "")
        if it.kind == "query":
            return Result("speak", intent=it.id, score=score, speech=readouts.answer(it.id, frame))
        if it.kind == "field":
            speech = readouts.answer_field(it.field, frame)
            if not question and _polarity(norm, it) is not None:
                speech = "The game doesn't let me change that. " + speech
            return Result("speak", intent=it.id, score=score, speech=speech)
        if it.kind == "action":
            return Result("confirm_needed" if it.confirm else "action", intent=it.id,
                          action=it.action, hold_ms=it.hold_ms, score=score, speech=it.say)
        return self._device(it, norm, question, frame, score)

    def _device(self, it: Intent, norm: str, question: bool, frame, score: float) -> Result:
        current = readouts.device_state(it.state, frame)
        want = _polarity(norm, it)
        name_on = it.on_say or f"{it.id} on"
        name_off = it.off_say or f"{it.id} off"

        if _starts_question(norm) or (question and want is None):
            if current is None:
                return Result("speak", intent=it.id, score=score, speech="I can't tell from here.")
            return Result("speak", intent=it.id, score=score,
                          speech=f"{name_on if current else name_off}.")

        if want is None:  # bare "landing gear" / "toggle the lights"
            if current is not None:
                want = not current
            elif it.toggle:
                return Result("action", intent=it.id, action=it.toggle, score=score, speech="")
            else:
                return Result("unknown", intent=it.id, score=score, speech="On or off?")

        if current is not None and current == want:
            return Result("speak", intent=it.id, score=score,
                          speech=f"Already {(name_on if want else name_off).split()[-1].lower()}.")
        action = it.on if want else it.off
        if action is None and it.toggle and (current is None or current != want):
            action = it.toggle
        if action is None:
            return Result("unknown", intent=it.id, score=score, speech="I can't do that one.")
        return Result("action", intent=it.id, action=action, score=score,
                      speech=name_on if want else name_off)

    def all_actions(self) -> set[str]:
        return set().union(*(i.actions() for i in self.intents.values()))


def _is_question(norm: str) -> bool:
    return _starts_question(norm) or norm.endswith("?") or " status" in f" {norm}"


def _starts_question(norm: str) -> bool:
    first = norm.split(" ", 1)[0]
    return first in _QUESTION_START


def _polarity(norm: str, it: Intent) -> bool | None:
    """True = on, False = off, None = not stated (toggle)."""
    words = norm.split()
    ws = set(words)
    # Device-specific words win: "gear up" is OFF, "power up" is ON.
    has_on, has_off = bool(ws & it.on_words), bool(ws & it.off_words)
    if has_on != has_off:
        return has_on
    padded = f" {norm} "
    if any(f" {p} " in padded for p in _ON_PHRASES):
        return True
    if any(f" {p} " in padded for p in _OFF_PHRASES):
        return False
    if ws & _TOGGLE and not (ws & (_ON | _OFF)):
        return None
    has_on, has_off = bool(ws & _ON), bool(ws & _OFF)
    if has_on != has_off:
        return has_on
    if has_on and has_off:  # "switch off" handled above; take the last one said
        for w in reversed(words):
            if w in _ON:
                return True
            if w in _OFF:
                return False
    return None


HELP = ("Hold your talk key and speak naturally. Ask for gear, lights, power, shields, "
        "flight assists, master modes, quantum, landing requests or doors, "
        "or ask for status, fuel, shields, speed, altitude, location or your mission.")
