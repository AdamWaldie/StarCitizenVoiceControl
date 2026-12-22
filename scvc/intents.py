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

_ON = {"on", "show", "up", "enable", "enabled", "activate", "engage", "start", "arm", "hot", "raise",
       "deploy", "extend", "open", "lock", "lower"}
_OFF = {"off", "hide", "down", "disable", "disabled", "deactivate", "disengage", "kill", "cut", "shut",
        "stop", "cold", "drop", "retract", "close", "unlock", "remove", "lose"}
_TOGGLE = {"toggle", "flip", "switch", "cycle"}
_HARD_TOGGLE = {"toggle", "flip"}          # always means toggle, whatever else is said
_UP = {"up", "increase", "raise", "higher", "faster", "more"}
_DOWN = {"down", "decrease", "lower", "slower", "less", "reduce", "drop"}
_ON_PHRASES = ("give me",
               "power up", "turn on", "switch on", "spin up", "light up", "fire up")
_OFF_PHRASES = ("power down", "turn off", "switch off", "shut down", "spin down", "shut off")
_QUESTION_START = {"is", "are", "am", "what", "whats", "what's", "how", "hows", "how's",
                   "do", "does", "did", "where", "which", "when", "can", "have", "has", "current",
                   "who", "whos", "who's", "why", "should", "will", "were", "was"}
_VERBS = {"reset", "clear", "recenter", "use", "fire", "set", "select", "ask", "contact",
          "request", "call", "tell"}
# Words that carry no topic of their own, for spotting chatter.
_STOP = {"the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "my", "our",
         "me", "we", "us", "i", "it", "its", "it's", "this", "that", "is", "are", "am",
         "be", "and", "or", "now", "please", "just", "all", "some", "any", "there", "here",
         "get", "go", "give", "let", "lets", "let's", "put", "make", "back", "again", "right",
         "s", "im", "i'm", "by", "from", "so", "very", "really", "we're", "were", "got", "have", "has", "did", "do", "does"}
MAX_UNEXPLAINED = 3
_NARRATIVE = {"got", "was", "were", "had", "said", "took", "went", "been"}
# Talking to or about people ("can you" is already stripped as politeness).
_PEOPLE = {"you", "your", "you're", "youre", "ya", "he", "his", "him", "she", "her", "guys",
           "guy", "dude", "bro", "lol", "mate"}
ACTION_MARGIN = 0.06
# Strict mode (config `strict = true`): a firmer match and less off-topic talk
# before anything acts. Readouts are unaffected.
STRICT_ACTION_MARGIN = 0.10
STRICT_MAX_UNEXPLAINED = 2
# Words that make a statement a request for information ("shields report").
_QUESTION_WORDS = {"status", "report", "check", "state", "reading", "readout"}
_FILLER = re.compile(r"^(ok|okay)\b|\b(please|computer|hey|uh|um|could you|can you|would you)\b")

# Words that say HOW (on/off/toggle), not WHAT. They are left out of the meaning
# match so "toggle ship power" isn't pulled toward "toggle flashlight"; the
# polarity logic reads them instead. Identity-bearing verbs (lock, open, raise)
# are kept.
_CONTROL_WORDS = {"toggle", "flip", "turn", "switch", "on", "off", "enable", "disable",
                  "activate", "deactivate", "the", "a", "my", "our", "please", "now"}

# Common speech-to-text spellings of ship terms, and number words.
_STT_FIXES = [
    (r"\bgimme\b", "give me"), (r"\bre center\b", "recenter"), (r"\bo two\b|\bo2\b", "oxygen"),
    (r"\bgees\b|\bg's\b|\bgs\b", "g"), (r"\ba u e c\b|\bauec\b", "uec"),
    (r"\bv ?toll?\b|\bv tall\b|\bvee tol\b", "vtol"), (r"\bmobi ?glass?\b", "mobiglas"),
    (r"\bgimbles?\b", "gimbals"), (r"\bs c m\b", "scm"), (r"\ba t c\b", "atc"),
    (r"\bi f c s\b", "ifcs"), (r"\be s p\b", "esp"), (r"\bq ?t\b|\bq(?= fuel)", "quantum"),
    (r"\balt\b", "altitude"), (r"\bprox\b", "proximity"), (r"\bnav\b", "nav"),
    (r"\bquantanium\b", "quantainium"), (r"\bsal vage\b", "salvage"),
    (r"\bgrav comp\b", "gravity compensation"), (r"\bsit ?rep\b|\bcitrip+e?\b", "sitrep"),
    (r"\bfirst\b|\bone\b", "1"), (r"\bsecond\b|\btwo\b", "2"),
    (r"\bthird\b|\bthree\b", "3"),
]
_STT_RE = [(re.compile(a), b) for a, b in _STT_FIXES]


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for rx, rep in _STT_RE:
        t = rx.sub(rep, t)
    return t


def content(norm: str) -> str:
    """The words that say WHAT is meant, for the meaning match."""
    words = [w for w in norm.split() if w not in _CONTROL_WORDS]
    return " ".join(words) or norm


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
    up: str | None = None         # adjust actions ("limiter up / down")
    down: str | None = None
    up_say: str = ""
    down_say: str = ""
    on_say: str = ""
    off_say: str = ""
    on_words: set[str] = field(default_factory=set)
    off_words: set[str] = field(default_factory=set)
    field: str | None = None      # catalog field id, for kind = "field" readouts
    bias: float = 0.0             # added to the score; generated intents are < 0
    generated: bool = False

    def actions(self) -> set[str]:
        return {a for a in (self.on, self.off, self.toggle, self.action, self.up, self.down) if a}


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
    def __init__(self, intents: list[Intent], embedder=None, threshold: float = 0.45,
                 strict: bool = False):
        self.embedder = embedder or NgramEmbedder()
        self.threshold = threshold
        self.strict = strict
        self._index(intents)

    def _index(self, intents: list[Intent]) -> None:
        self.intents = {i.id: i for i in intents}
        # action -> device that controls it, so a command aimed at a read-only
        # field ("switch off the vtol thrusters") reaches the switch.
        self._device_for: dict[str, str] = {}
        for it in self.intents.values():
            if it.kind == "device":
                for a in it.actions():
                    self._device_for.setdefault(a, it.id)
        self._labels: list[str] = []
        self._vocab: dict[str, set[str]] = {}
        texts: list[str] = []
        for it in self.intents.values():
            for ex in it.examples:
                self._labels.append(it.id)
                texts.append(content(normalize(ex)))
            it_words = {w for ex in it.examples for w in normalize(ex).split()}
            self._vocab[it.id] = it_words | {w[:5] for w in it_words}
        self._domain = set().union(*self._vocab.values()) if self._vocab else set()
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
        q = self.embedder.encode([content(normalize(text))])[0]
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
        norm = cleaned        # "can you lower the gear" is a command, not a question
        question = _is_question(norm)
        commanding = not question and (bool(set(norm.split()) & (_TOGGLE | _ON | _OFF | _VERBS))
                                       or any(f" {p} " in f" {norm} " for p in _ON_PHRASES + _OFF_PHRASES))

        # Questions prefer readouts/devices; commands prefer things that act.
        if len(ranked) > 1:
            for cand, s in ranked[1:]:
                kind = self.intents[cand].kind
                top_kind = self.intents[intent_id].kind
                # A readout can't be commanded: "toggle doors" means the doors.
                if commanding and top_kind in ("query", "field") and kind in ("device", "action") \
                        and score - s <= (0.3 if set(norm.split()) & (_HARD_TOGGLE | _VERBS) else 0.06):
                    intent_id, score = cand, s
                    break
                if score - s > 0.06:
                    break
                if question and top_kind == "action" and kind in ("query", "field", "device"):
                    intent_id, score = cand, s
                    break

        # Close calls go to the intent that explains more of what was said:
        # "sensor power status" is the sensors, not power in general.
        near = [(c, s) for c, s in ranked if score - s <= 0.08]
        if len(near) > 1:
            best = min(near, key=lambda cs: len(self._unexplained(norm, self.intents[cs[0]])))
            if len(self._unexplained(norm, self.intents[best[0]])) < \
                    len(self._unexplained(norm, self.intents[intent_id])):
                intent_id, score = best

        it = self.intents[intent_id]
        if it.kind == "field" and commanding and it.field:
            from . import catalog
            f = catalog.load().get(it.field)
            dev = self._device_for.get(f.toggle_action) if f and f.toggle_action else None
            if dev:
                it = self.intents[dev]
        # Chatter mentions a command in passing ("those landing lights at lorville
        # are so bright"): too many words the match doesn't explain -> ask again.
        # An order that opens with its own verb ("jettison the volatiles before
        # they blow") may carry a little more.
        first = norm.split(" ", 1)[0]
        opening = {ex.split(" ", 1)[0] for ex in it.examples} if it.kind == "action" else set()
        imperative = (not question and (first in opening or first in _ON | _OFF | _VERBS | _TOGGLE
                                        | _UP | _DOWN)
                      and not set(norm.split()) & (_PEOPLE - {"your", "us"}))
        # Words other commands use (ship talk) count half; anything else counts whole.
        # Talking to someone ("dude", "you") or telling a story ("got melted") is
        # how chatter sounds; orders are said in the present.
        off_topic = sum(2.0 if w in _PEOPLE else 0.5 if w in self._domain else 1.0
                        for w in self._unexplained(norm, it, imperative))
        if not question and set(norm.split()) & _NARRATIVE:
            off_topic += 1
        limit = STRICT_MAX_UNEXPLAINED if self.strict else MAX_UNEXPLAINED + imperative
        if off_topic >= limit and it.id not in ("help", "repeat"):
            score = min(score, self.threshold - 0.01)
        # "I love this ship" is chatter, not a request for the ship's name.
        if not question and norm.split(" ", 1)[0] in ("i", "im", "i'm") and score < 0.7:
            score = min(score, self.threshold - 0.01)
        # A question never fires an action ("is the quantum drive ready"):
        # answer from the nearest readout, or ask again.
        if it.kind == "action" and question:
            alt = next(((c, s) for c, s in ranked[1:] if self.intents[c].kind != "action"
                        and score - s <= 0.15), None)
            if alt:
                it, score = self.intents[alt[0]], alt[1]
            else:
                score = min(score, self.threshold - 0.01)
        # Actions need a firmer match than readouts: acting on chatter is worse
        # than asking again.
        harmless = it.kind == "action" and (it.action or "").startswith("emote_") and not self.strict
        margin = STRICT_ACTION_MARGIN if self.strict else ACTION_MARGIN
        if it.kind in ("action", "device") and not question and not harmless \
                and score < self.threshold + margin:
            score = min(score, self.threshold - 0.01)
        if score < self.threshold:
            return Result("unknown", score=score, speech="Say again?")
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
        ws = set(norm.split())
        if (it.up or it.down) and not question and not (ws & _HARD_TOGGLE):
            if it.up and ws & _UP:
                return Result("action", intent=it.id, action=it.up, score=score, speech=it.up_say or "Up")
            if it.down and ws & _DOWN:
                return Result("action", intent=it.id, action=it.down, score=score,
                              speech=it.down_say or "Down")
        want = _polarity(norm, it)
        name_on = it.on_say or f"{it.id} on"
        name_off = it.off_say or f"{it.id} off"

        # A name on its own ("landing gear") reads the state; changing it needs a
        # direction or "toggle", so a stray word never flips a switch.
        if question or (want is None and not ws & _TOGGLE):
            if current is None and not question and not it.state:
                return Result("unknown", intent=it.id, score=score, speech="On or off?")
            if current is None:
                return Result("speak", intent=it.id, score=score, speech="I can't tell from here.")
            return Result("speak", intent=it.id, score=score,
                          speech=f"{name_on if current else name_off}.")

        if want is None:  # "toggle the lights"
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

    def _unexplained(self, norm: str, it: Intent, imperative: bool = False) -> list[str]:
        vocab = self._vocab.get(it.id, set())
        general = (_STOP | _ON | _OFF | _TOGGLE | _VERBS | _UP | _DOWN | _QUESTION_START
                   | _QUESTION_WORDS | _CONTROL_WORDS | it.on_words | it.off_words)
        people = _PEOPLE - {"your", "us"} if imperative else _PEOPLE   # "show us your moves"
        return [w for w in norm.split()
                if w in people
                or (w not in general and w not in vocab and w[:5] not in vocab and not w.isdigit())]

    def all_actions(self) -> set[str]:
        return set().union(*(i.actions() for i in self.intents.values()))


def _is_question(norm: str) -> bool:
    if norm.startswith(("do the ", "do a ", "do an ", "do some ")):   # "do the chicken dance"
        return False
    if _starts_question(norm):
        return True
    if norm.split(" ", 1)[0] in _VERBS | _TOGGLE:   # "clear the peak g reading"
        return False
    return bool(set(norm.split()) & _QUESTION_WORDS)


def _starts_question(norm: str) -> bool:
    first = norm.split(" ", 1)[0]
    return first in _QUESTION_START


def _polarity(norm: str, it: Intent) -> bool | None:
    """True = on, False = off, None = not stated (toggle)."""
    words = norm.split()
    ws = set(words)
    if ws & _HARD_TOGGLE:
        return None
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
