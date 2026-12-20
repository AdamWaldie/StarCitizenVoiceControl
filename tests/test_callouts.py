"""Callouts speak on threshold crossings, once, and never act."""

from scvc.callouts import Callouts
from scvc.mock_server import _initial_state
from scvc import readouts


def _feed(c, frame, n=10):
    for _ in range(n):
        c.on_frame(frame)


def test_shield_low_fires_once_with_hysteresis():
    said = []
    c = Callouts(said.append, ["shields_low"])
    f = _initial_state()
    _feed(c, f)                      # 81%: arms
    f.vehicle.state.shields.level = 0.2
    _feed(c, f)
    _feed(c, f)                      # still low: no repeat
    assert said == ["Shields at 20 percent."]
    f.vehicle.state.shields.level = 0.27  # inside hysteresis band: stays quiet
    _feed(c, f)
    f.vehicle.state.shields.level = 0.1
    _feed(c, f)
    assert len(said) == 1


def test_disabled_rules_are_silent():
    said = []
    c = Callouts(said.append, [])
    f = _initial_state()
    _feed(c, f)
    f.vehicle.state.shields.level = 0.05
    _feed(c, f)
    assert said == []


def test_quantum_arrival():
    said = []
    c = Callouts(said.append, ["quantum_arrived"])
    f = _initial_state()
    qt = readouts.QT
    f.vehicle.state.quantum_travel.state = qt.QUANTUM_TRAVEL_STATE_TRAVELING
    _feed(c, f)
    f.vehicle.state.quantum_travel.state = qt.QUANTUM_TRAVEL_STATE_COOLDOWN
    _feed(c, f)
    assert said == ["Quantum travel complete."]


def test_callouts_have_no_way_to_act():
    # Structural guard for CIG's terms: telemetry must never trigger an action.
    c = Callouts(lambda s: None, ["shields_low"])
    assert not any("trigger" in name for name in dir(c))
