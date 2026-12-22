"""End-to-end over real gRPC against the mock game: auth, stream, actions, replies."""

import time

import pytest

from scvc.intents import IntentEngine, NgramEmbedder
from scvc.mock_server import serve
from scvc.service import VoiceService
from scvc.telemetry import TelemetryClient


class FakeSpeaker:
    def __init__(self):
        self.said, self.last = [], ""

    def say(self, text, interrupt=False):
        self.said.append(text)
        self.last = text

    def tone(self):
        pass


@pytest.fixture()
def game():
    server, servicer, port = serve(0, "secret", interval=0.01)
    yield servicer, port
    server.stop(0)


def _client(port, passphrase="secret"):
    c = TelemetryClient("127.0.0.1", port, passphrase)
    c.start()
    deadline = time.time() + 5
    while c.latest is None and time.time() < deadline:
        time.sleep(0.02)
    return c


def _wait(pred, timeout=2.0):
    deadline = time.time() + timeout
    while not pred() and time.time() < deadline:
        time.sleep(0.02)
    return pred()


@pytest.fixture()
def svc(game):
    servicer, port = game
    client = _client(port)
    engine = IntentEngine.load(embedder=NgramEmbedder())
    s = VoiceService(engine, client, FakeSpeaker())
    yield s, servicer
    client.stop()


def test_stream_and_auth(game):
    _, port = game
    c = _client(port)
    assert c.connected and c.latest.vehicle.state.name == "Mock Cutlass"
    c.stop()
    bad = _client(port, "wrong")
    assert bad.latest is None and "passphrase" in (bad.last_error or "")
    bad.stop()


def test_gear_round_trip(svc):
    s, game = svc
    assert s.handle_text("gear down") == "Gear down"
    assert game.triggered[-1] == ("v_deploy_landing_system", 0)
    # the next frame shows it deployed, so the engine refuses to resend
    assert _wait(lambda: s.engine.parse("gear down", s.client.latest).kind == "speak")
    assert s.handle_text("gear down").startswith("Already")
    assert len(game.triggered) == 1


def test_readout_uses_live_frame(svc):
    s, _ = svc
    assert s.handle_text("fuel status") == "Hydrogen 64 percent, quantum 88 percent."
    assert "Weak: back 40" in s.handle_text("shield status")


def test_confirmation_flow(svc):
    s, game = svc
    assert s.handle_text("eject") == "Confirm eject?"
    assert game.triggered == []
    assert s.handle_text("cancel") == "Cancelled."
    s.handle_text("eject")
    s.handle_text("confirm")
    assert game.triggered == [("v_eject", 0)]


def test_hold(svc):
    s, game = svc
    s.handle_text("charged ping")
    assert game.triggered[-1] == ("v_invoke_ping", 2000)


def test_dry_run_sends_nothing(svc):
    s, game = svc
    s.dry_run = True
    assert s.handle_text("lights on") == "Lights on"
    assert game.triggered == []
