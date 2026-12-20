"""Client for the Star Citizen local telemetry service (gRPC, 127.0.0.1:2942).

The official CIG .proto files in ``scvc/proto/`` are compiled in memory at import
time, so a new SDK release is a drop-in replacement for those two files.

Cost: one background thread blocked on the stream. Each ~20 Hz frame is decoded
by grpc and stored as ``latest``; nothing else happens per frame unless
callouts are enabled.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path
from typing import Callable

import grpc

log = logging.getLogger(__name__)

PROTO_ROOT = Path(__file__).resolve().parent / "proto"
_API_PROTO = "sc/game/telemetry/v1/api.proto"
_TYPES_PROTO = "sc/game/telemetry/v1/types.proto"


class _Messages:
    """One namespace over api_pb2 and types_pb2, so callers just use ``pb.X``."""

    def __init__(self, *mods):
        self._mods = mods
        self.DESCRIPTOR = mods[0].DESCRIPTOR

    def __getattr__(self, name):
        for m in self._mods:
            if hasattr(m, name):
                return getattr(m, name)
        raise AttributeError(name)


def load_protos():
    """Compile the bundled protos in memory. Returns (messages, services_module)."""
    root = str(PROTO_ROOT)
    added = root not in sys.path
    if added:
        sys.path.insert(0, root)
    try:
        api, services = grpc.protos_and_services(_API_PROTO)
        types = grpc.protos(_TYPES_PROTO)
        return _Messages(api, types), services
    finally:
        if added:
            sys.path.remove(root)


pb, pb_grpc = load_protos()

STATUS_NAMES = {
    v.number: v.name.removeprefix("TRIGGER_GAME_ACTION_STATUS_")
    for v in pb.DESCRIPTOR.enum_types_by_name["TriggerGameActionStatus"].values
}


class TelemetryClient:
    """Keeps the latest telemetry frame and sends player-initiated game actions."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2942, passphrase: str = "",
                 on_frame: Callable[[object], None] | None = None):
        self.target = f"{host}:{port}"
        self._metadata = (("authorization", f"Bearer {passphrase}"),)
        self._channel = grpc.insecure_channel(self.target)
        self._stub = pb_grpc.GameTelemetryServiceStub(self._channel)
        self._on_frame = on_frame
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream = None
        self.latest = None            # most recent TelemetryStreamResponse
        self.latest_at = 0.0          # time.monotonic() of last frame
        self.last_error: str | None = None
        self._actions: dict[str, object] | None = None

    # ---- stream -------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="sc-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.cancel()
        self._channel.close()

    @property
    def connected(self) -> bool:
        return self.latest is not None and time.monotonic() - self.latest_at < 2.0

    def _run(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self._stream = self._stub.TelemetryStream(
                    pb.TelemetryStreamRequest(), metadata=self._metadata)
                for frame in self._stream:
                    self.latest = frame
                    self.latest_at = time.monotonic()
                    if self.last_error:
                        log.info("telemetry connected to %s", self.target)
                        self.last_error = None
                    backoff = 1.0
                    if self._on_frame is not None:
                        self._on_frame(frame)
            except grpc.RpcError as e:
                if self._stop.is_set():
                    return
                msg = _describe(e)
                if msg != self.last_error:
                    log.warning("telemetry: %s", msg)
                self.last_error = msg
                if e.code() == grpc.StatusCode.UNAUTHENTICATED:
                    backoff = 10.0  # retrying a wrong passphrase only trips the game's lockout
            self._stop.wait(backoff)
            backoff = min(backoff * 2, 10.0)

    def snapshot(self, timeout: float = 1.5):
        """On-demand mode: open the stream, keep one frame, close it.

        Used instead of ``start()`` when nothing needs continuous data, so the
        service costs nothing between utterances. Returns the frame or None.
        """
        try:
            stream = self._stub.TelemetryStream(pb.TelemetryStreamRequest(),
                                                metadata=self._metadata, timeout=timeout)
            frame = next(iter(stream))
            stream.cancel()
        except (grpc.RpcError, StopIteration) as e:
            if isinstance(e, grpc.RpcError):
                self.last_error = _describe(e)
                log.warning("telemetry: %s", self.last_error)
            return None
        self.latest, self.latest_at, self.last_error = frame, time.monotonic(), None
        return frame

    # ---- actions ------------------------------------------------------------
    def list_actions(self, refresh: bool = False) -> dict[str, object]:
        """Return {action_name: TriggerableAction}. Cached; empty if unavailable."""
        if self._actions is None or refresh:
            try:
                resp = self._stub.ListTriggerableActions(
                    pb.ListTriggerableActionsRequest(), metadata=self._metadata, timeout=3)
                self._actions = {a.action_name: a for a in resp.actions}
            except grpc.RpcError as e:
                self.last_error = _describe(e)
                log.warning("list actions: %s", self.last_error)
                return {}
        return self._actions

    def trigger(self, action_name: str, hold_ms: int | None = None) -> tuple[str, str]:
        """Trigger one game action. Returns (status_name, message)."""
        req = pb.TriggerGameActionRequest(action_name=action_name)
        if hold_ms:
            req.hold_ms = hold_ms
        try:
            resp = self._stub.TriggerGameAction(req, metadata=self._metadata, timeout=3)
        except grpc.RpcError as e:
            return "RPC_ERROR", _describe(e)
        return STATUS_NAMES.get(resp.status, str(resp.status)), resp.message


def _describe(e: grpc.RpcError) -> str:
    code = e.code()
    if code == grpc.StatusCode.UNAUTHENTICATED:
        return "passphrase rejected: copy it again from the game's Comms options"
    if code == grpc.StatusCode.UNAVAILABLE:
        return "game telemetry not reachable (is the game running with Game Telemetry on?)"
    if code == grpc.StatusCode.RESOURCE_EXHAUSTED:
        return "game locked out after wrong passphrases; waiting"
    return f"{code.name}: {e.details()}"
