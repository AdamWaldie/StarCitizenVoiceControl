"""Spoken warnings from telemetry, without being asked. Off by default.

These only SPEAK. They never trigger a game action: CIG's developer terms
allow a display to update from telemetry but forbid telemetry from triggering
gameplay actions.

Checked twice a second (every 10th frame), with hysteresis so a value
hovering at a threshold doesn't repeat itself.
"""

from __future__ import annotations

import time
from typing import Callable

from . import readouts
from .telemetry import pb

QT = pb.QuantumTravelState


class _Low:
    """Fires once when ratio drops below ``low``; re-arms above ``low + 0.05``."""

    def __init__(self, low: float, getter: Callable, text: Callable[[float], str]):
        self.low, self.getter, self.text, self.armed = low, getter, text, False

    def check(self, f) -> str | None:
        v = self.getter(f)
        if v is None:
            self.armed = False
            return None
        if v >= self.low + 0.05:
            self.armed = True
        elif v < self.low and self.armed:
            self.armed = False
            return self.text(v)
        return None


def _veh(f):
    return f.vehicle.state if f.HasField("vehicle") else None


def _shields(f):
    v = _veh(f)
    return v.shields.level if v is not None and v.HasField("shields") else None


def _hull(f):
    v = _veh(f)
    return v.health if v is not None and v.HasField("health") else None


def _fuel(f):
    v = _veh(f)
    return v.flight.instruments.hydrogen_fuel if v is not None and v.HasField("flight") else None


def _qfuel(f):
    v = _veh(f)
    if v is None or not v.HasField("flight") or not v.flight.instruments.HasField("quantum_fuel"):
        return None
    return v.flight.instruments.quantum_fuel


def _oxygen(f):
    if not f.HasField("actor"):
        return None
    g = f.actor.vitals.oxygen
    return g.current / g.max if g.max > 0 else None


class Callouts:
    def __init__(self, speak: Callable[[str], None], enabled: list[str]):
        self._speak = speak
        rules = {
            "shields_low": _Low(0.25, _shields, lambda v: f"Shields at {round(v * 100)} percent."),
            "hull_low": _Low(0.35, _hull, lambda v: f"Hull integrity {round(v * 100)} percent."),
            "fuel_low": _Low(0.15, _fuel, lambda v: f"Hydrogen low, {round(v * 100)} percent."),
            "quantum_fuel_low": _Low(0.10, _qfuel, lambda v: f"Quantum fuel low, {round(v * 100)} percent."),
            "oxygen_low": _Low(0.25, _oxygen, lambda v: f"Oxygen {round(v * 100)} percent."),
        }
        self._rules = [r for k, r in rules.items() if k in enabled]
        self._quantum = "quantum_arrived" in enabled
        self._major = "major_warning" in enabled
        self._qt_prev = None
        self._warn_prev: set[str] = set()
        self._n = 0
        self._last_spoken = 0.0

    def on_frame(self, f) -> None:
        self._n += 1
        if self._n % 10:
            return
        lines = [t for r in self._rules if (t := r.check(f))]
        if self._quantum:
            v = _veh(f)
            st = v.quantum_travel.state if v is not None and v.HasField("quantum_travel") else None
            if self._qt_prev == QT.QUANTUM_TRAVEL_STATE_TRAVELING and st != self._qt_prev:
                lines.append("Quantum travel complete.")
            self._qt_prev = st
        if self._major:
            now = {n for n, major in readouts.warnings(f) if major}
            new = now - self._warn_prev
            if new:
                lines.append("Warning: " + ", ".join(sorted(new)) + ".")
            self._warn_prev = now
        if lines and time.monotonic() - self._last_spoken > 2.0:
            self._last_spoken = time.monotonic()
            self._speak(" ".join(lines))
