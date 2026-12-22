"""Glue: utterance text -> intent -> (at most one) game action -> spoken reply."""

from __future__ import annotations

import logging
import time

from .intents import BLOCKED_ACTIONS, IntentEngine, Result

log = logging.getLogger(__name__)

STATUS_SPEECH = {
    "MAP_INACTIVE": "Not available right now.",
    "FILTERED": "The game is blocking that right now.",
    "RATE_LIMITED": "Too quick, try again.",
    "UNKNOWN_ACTION": "The game doesn't know that action.",
    "FAILED": "That didn't work.",
    "HOLD_NOT_ALLOWED": "That one can't be held.",
}


class VoiceService:
    def __init__(self, engine: IntentEngine, client, speaker, ack: str = "speech",
                 dry_run: bool = False, confirm_seconds: float = 6.0, on_demand: bool = False):
        self.engine = engine
        self.client = client
        self.speaker = speaker
        self.ack = ack
        self.dry_run = dry_run
        self.confirm_seconds = confirm_seconds
        self.on_demand = on_demand
        self._pending: tuple[Result, float] | None = None
        self._synced = False

    def sync_actions(self) -> None:
        """Once the game answers, regenerate coverage from its real action list,
        so actions added in a later game build get voice commands automatically."""
        if self._synced or self.client is None:
            return
        live = self.client.list_actions()
        if not live:
            return
        self._synced = True
        actions = {n: {"category": a.category, "holdable": a.holdable} for n, a in live.items()}
        n = self.engine.add_coverage(actions)
        log.info("game offers %d actions; %d generated intents", len(actions), n)

    # -----------------------------------------------------------------------
    def handle_text(self, text: str) -> str:
        """Process one utterance. Returns what was said (also spoken)."""
        if self.client is not None and self.on_demand:
            self.client.snapshot()  # one fresh frame (<= one stream interval)
        frame = self.client.latest if self.client is not None else None
        self.sync_actions()
        r = self.engine.parse(text, frame)
        log.info("heard %r -> %s %s (%.2f)", text, r.kind, r.action or r.intent or "", r.score)
        reply = self._dispatch(r)
        if reply:
            self.speaker.say(reply, interrupt=True)
        return reply

    def _dispatch(self, r: Result) -> str:
        pending, self._pending = self._pending, None
        if pending and time.monotonic() - pending[1] > self.confirm_seconds:
            pending = None

        if r.kind == "confirm":
            return self._act(pending[0]) if pending else "Nothing to confirm."
        if r.kind == "cancel":
            return "Cancelled." if pending else "Okay."
        if r.kind == "repeat":
            return self.speaker.last or "I haven't said anything."
        if r.kind == "confirm_needed":
            self._pending = (r, time.monotonic())
            return f"Confirm {(r.intent or 'that').replace('_', ' ')}?"
        if r.kind == "action":
            return self._act(r)
        return r.speech  # speak / unknown

    def _act(self, r: Result) -> str:
        action = r.action
        if not action or action in BLOCKED_ACTIONS:
            return "I won't do that."
        if self.client is not None:
            available = self.client.list_actions()
            if available and action not in available:
                return "That action isn't offered by the game. Is Game Telemetry Actions on?"
        if self.dry_run or self.client is None:
            log.info("dry run: would trigger %s%s", action, f" hold {r.hold_ms}ms" if r.hold_ms else "")
            return self._ack(r.speech)
        status, message = self.client.trigger(action, r.hold_ms)
        log.info("trigger %s -> %s %s", action, status, message)
        if status == "OK":
            return self._ack(r.speech)
        if status == "RPC_ERROR":
            return "Can't reach the game."
        return STATUS_SPEECH.get(status, f"Game said {status.lower()}.")

    def _ack(self, text: str) -> str:
        if self.ack == "tone":
            self.speaker.tone()
            return ""
        if self.ack == "none":
            return ""
        return text
