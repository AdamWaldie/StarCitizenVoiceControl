"""Turn a telemetry frame into short spoken sentences, and read device states.

Every function takes the latest ``TelemetryStreamResponse`` (or None) and only
reads it. Field meanings and units are from the official SDK 5.0.4 protos.
"""

from __future__ import annotations

from typing import Callable, Optional

from . import catalog
from .telemetry import pb

DEPLOY = pb.VehicleComponentDeploymentState
DOOR = pb.VehicleDoorState
ANN = pb.VehicleAnnunciator
QT = pb.QuantumTravelState

NOT_IN_SHIP = "You're not at a ship's controls."
NO_DATA = "No telemetry from the game."


# ---------------------------------------------------------------- helpers ----
def _vehicle(f):
    if f is None or not f.HasField("vehicle"):
        return None
    return f.vehicle.state


def _flight(f):
    v = _vehicle(f)
    return v.flight if v is not None and v.HasField("flight") else None


def _actor(f):
    return f.actor if f is not None and f.HasField("actor") else None


def pct(x: float) -> str:
    return f"{round(max(0.0, min(1.0, x)) * 100)} percent"


def _gauge_pct(g) -> Optional[float]:
    return g.current / g.max if g.max > 0 else None


def _distance(m: float) -> str:
    if m >= 1e9:
        return f"{m / 1e9:.1f} million kilometres"
    if m >= 10_000:
        return f"{m / 1000:,.0f} kilometres"
    if m >= 1000:
        return f"{m / 1000:.1f} kilometres"
    return f"{m:.0f} metres"


def _duration(s: float) -> str:
    s = int(round(s))
    if s >= 3600:
        return f"{s // 3600} hours {s % 3600 // 60} minutes"
    if s >= 60:
        return f"{s // 60} minutes {s % 60} seconds"
    return f"{s} seconds"


def _deployed(state) -> Optional[bool]:
    if state in (DEPLOY.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED,
                 DEPLOY.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYING):
        return True
    if state in (DEPLOY.VEHICLE_COMPONENT_DEPLOYMENT_STATE_RETRACTED,
                 DEPLOY.VEHICLE_COMPONENT_DEPLOYMENT_STATE_RETRACTING):
        return False
    return None


def _avail(getter: Callable) -> Callable:
    """Wrap a getter returning an Availability: None if the system isn't fitted."""
    def read(f):
        fl = _flight(f)
        if fl is None:
            return None
        a = getter(fl.settings)
        return a.active if a.enabled else None
    return read


# ---------------------------------------------------------- device states ----
# Each returns True (on / deployed / locked), False, or None (unknown/not fitted).
def _gear(f):
    fl = _flight(f)
    return _deployed(fl.state.gear) if fl is not None and fl.state.HasField("gear") else None


def _vtol(f):
    fl = _flight(f)
    return _deployed(fl.state.vtol) if fl is not None and fl.state.HasField("vtol") else None


def _transform(f):
    fl = _flight(f)
    if fl is None or not fl.state.HasField("transformation"):
        return None
    return _deployed(fl.state.transformation)


def _decoupled(f):
    coupled = _avail(lambda s: s.ifcs_coupled)(f)
    return None if coupled is None else not coupled


def _power(field: str):
    def read(f):
        v = _vehicle(f)
        return getattr(v.power, field) if v is not None and v.HasField("power") else None
    return read


def _lights(f):
    v = _vehicle(f)
    return v.lights_enabled if v is not None else None


def _light_amp(f):
    if f is not None and f.HasField("turret"):
        return f.turret.light_amplification
    fl = _flight(f)
    return fl.settings.flight_light_amplification if fl is not None else None


def _doors_open(f):
    v = _vehicle(f)
    if v is None or not v.HasField("doors"):
        return None
    s = v.doors.open_state
    return {DOOR.DOOR_OPEN_STATE_OPENED: True, DOOR.DOOR_OPEN_STATE_CLOSED: False}.get(s)


def _doors_locked(f):
    v = _vehicle(f)
    if v is None or not v.HasField("doors"):
        return None
    s = v.doors.lock_state
    return {DOOR.DOOR_LOCK_STATE_LOCKED: True, DOOR.DOOR_LOCK_STATE_UNLOCKED: False}.get(s)


def _weapons_setting(field: str):
    def read(f):
        if f is None or not f.HasField("weapons"):
            return None
        return getattr(f.weapons.settings, field)
    return read


STATES: dict[str, Callable] = {
    "gear": _gear,
    "vtol": _vtol,
    "transform": _transform,
    "decoupled": _decoupled,
    "gravity_comp": _avail(lambda s: s.ifcs_gravity_compensation),
    "esp": _avail(lambda s: s.ifcs_esp),
    "gsafe": _avail(lambda s: s.ifcs_g_safe),
    "proximity_assist": _avail(lambda s: s.ifcs_proximity_assist),
    "speed_limiter": _avail(lambda s: s.ifcs_speed_limiter),
    "stability": _avail(lambda s: s.ifcs_stability),
    "wind_comp": _avail(lambda s: s.ifcs_wind_compensation),
    "power": _power("powerplants"),
    "shield_power": _power("shield_generators"),
    "weapon_power": _power("weapons"),
    "thruster_power": _power("engines"),
    "lights": _lights,
    "light_amp": _light_amp,
    "doors_open": _doors_open,
    "doors_locked": _doors_locked,
    "gimbals_locked": _weapons_setting("gimbals_locked"),
    "staggered_fire": _weapons_setting("staggered_fire"),
}


def device_state(name: str | None, frame) -> Optional[bool]:
    if not name:
        return None
    if name.startswith("field:"):
        f = _catalog().get(name[6:])
        return catalog.as_bool(f, frame) if f is not None else None
    if name not in STATES:
        return None
    return STATES[name](frame)


_CATALOG = None


def _catalog():
    global _CATALOG
    if _CATALOG is None:
        _CATALOG = catalog.load()
    return _CATALOG


def answer_field(field_id: str | None, frame) -> str:
    f = _catalog().get(field_id or "")
    if f is None:
        return "I don't have that readout."
    if frame is None:
        return NO_DATA
    return catalog.say(f, frame)


# ---------------------------------------------------------------- queries ----
def q_fuel(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    i = fl.instruments
    out = f"Hydrogen {pct(i.hydrogen_fuel)}"
    if i.HasField("quantum_fuel"):
        out += f", quantum {pct(i.quantum_fuel)}"
    return out + "."


def q_quantum_fuel(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    if not fl.instruments.HasField("quantum_fuel"):
        return "This ship has no quantum fuel."
    return f"Quantum fuel {pct(fl.instruments.quantum_fuel)}."


def q_shields(f):
    v = _vehicle(f)
    if v is None:
        return NOT_IN_SHIP
    if not v.HasField("shields"):
        return "No shields on this vehicle."
    s = v.shields
    out = f"Shields at {pct(s.level)}"
    if len(s.faces) == 4:
        names = ("front", "back", "left", "right")
        weak = [f"{n} {round(x * 100)}" for n, x in zip(names, s.faces) if x < 0.5]
        if weak:
            out += ". Weak: " + ", ".join(weak)
    elif len(s.faces) == 2:
        out += f". Front {round(s.faces[0] * 100)}, back {round(s.faces[1] * 100)}"
    return out + "."


def q_hull(f):
    v = _vehicle(f)
    if v is None:
        return NOT_IN_SHIP
    if not v.HasField("health"):
        return "Hull status unavailable."
    return f"Hull integrity {pct(v.health)}."


def q_speed(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    sp = fl.instruments.speed
    return f"{sp:,.0f} metres per second." if sp < 10_000 else f"{sp / 1000:,.0f} kilometres per second."


def q_altitude(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    i = fl.instruments
    parts = []
    if i.radar_altitude > 0:
        parts.append(f"{_distance(i.radar_altitude)} above ground")
    if i.HasField("altitude"):
        parts.append(f"{_distance(i.altitude)} above sea level")
    if not parts:
        return "No altitude reading here."
    vs = i.vertical_speed_indicator
    if abs(vs) >= 1:
        parts.append(f"{'climbing' if vs > 0 else 'descending'} at {abs(vs):.0f}")
    return ", ".join(parts).capitalize() + "."


def q_heading(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    return f"Heading {round(fl.instruments.heading) % 360:03d}."


def q_quantum(f):
    v = _vehicle(f)
    if v is None:
        return NOT_IN_SHIP
    if not v.HasField("quantum_travel"):
        return "No quantum drive data."
    q = v.quantum_travel
    dest = f" to {q.destination.display_name}" if q.HasField("destination") else ""
    if q.state == QT.QUANTUM_TRAVEL_STATE_TRAVELING:
        out = f"In quantum{dest}"
        if q.HasField("eta_seconds"):
            out += f", arriving in {_duration(q.eta_seconds)}"
        if q.HasField("remaining_distance_m"):
            out += f", {_distance(q.remaining_distance_m)} to go"
        return out + "."
    if q.state == QT.QUANTUM_TRAVEL_STATE_ALIGNING:
        return f"Aligning{dest}, spool {pct(q.spool_ratio)}, calibration {pct(q.calibration_ratio)}."
    if q.state == QT.QUANTUM_TRAVEL_STATE_COOLDOWN:
        return "Quantum drive cooling down."
    if q.state == QT.QUANTUM_TRAVEL_STATE_IDLE:
        return "Quantum drive ready."
    return "Quantum drive off."


def q_location(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    if not a.state.HasField("location"):
        return "Location unknown."
    loc = a.state.location
    names = [h.display_name for h in loc.hierarchy if h.display_name]
    out = ", ".join(reversed(names[-3:])) if names else "Unknown location"
    if loc.HasField("jurisdiction") and loc.jurisdiction.display_name:
        out += f". {loc.jurisdiction.display_name} jurisdiction"
    if loc.armistice_zone:
        out += ". Armistice zone"
    return out + "."


def q_credits(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    return f"{a.state.uec_balance:,} credits."


def q_crimestat(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    cs = a.state.crime_stat
    return "No crime stat." if cs == 0 else f"Crime stat {cs}."


def q_vitals(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    v = a.vitals
    parts = []
    for name, g in (("Health", v.health), ("oxygen", v.oxygen), ("hunger", v.hunger), ("thirst", v.thirst)):
        r = _gauge_pct(g)
        if r is not None:
            parts.append(f"{name} {round(r * 100)}")
    if v.body_temperature.max > 0:
        parts.append(f"body temperature {v.body_temperature.current:.0f} degrees")
    return (", ".join(parts) + ".") if parts else "Vitals unavailable."


def q_oxygen(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    r = _gauge_pct(a.vitals.oxygen)
    out = f"Oxygen {pct(r)}" if r is not None else "Oxygen unknown"
    if a.HasField("environment"):
        out += ". Air is breathable" if a.environment.breathable_atmosphere else ". Air is not breathable"
    return out + "."


def q_contract(f):
    a = _actor(f)
    if a is None:
        return NO_DATA
    c = a.state.tracked_contract if a.state.HasField("tracked_contract") else None
    if c is None or not c.HasField("details"):
        return "No tracked contract."
    d = c.details
    out = d.title or "Tracked contract"
    if d.objectives_total:
        out += f", {d.objectives_completed} of {d.objectives_total} objectives done"
    if d.HasField("current_objective") and d.current_objective.text:
        out += f". Next: {d.current_objective.text}"
    return out + "."


def q_countermeasures(f):
    if f is None or not f.HasField("weapons") or not f.weapons.countermeasures:
        return "No countermeasure data."
    names = {pb.Countermeasures.COUNTERMEASURE_TYPE_DECOY: "decoys",
             pb.Countermeasures.COUNTERMEASURE_TYPE_NOISE: "noise"}
    return ", ".join(f"{c.amount} {names.get(c.type, 'other')}" for c in f.weapons.countermeasures).capitalize() + "."


def q_weapons(f):
    if f is None or not f.HasField("weapons"):
        return "No weapons data."
    w = f.weapons
    powered = sum(x.is_powered for x in w.weapons)
    ready = sum(x.ready_to_fire for x in w.weapons)
    out = f"{ready} of {len(w.weapons)} weapons ready, {powered} powered"
    if w.preset_name:
        out += f". Group {w.preset_name}"
    return out + "."


def q_power(f):
    v = _vehicle(f)
    if v is None:
        return NOT_IN_SHIP
    if not v.HasField("power"):
        return "No power data."
    p = v.power
    names = {"powerplants": "power plant", "engines": "engines", "weapons": "weapons",
             "coolers": "coolers", "life_support": "life support", "shield_generators": "shields",
             "sensors": "sensors"}
    off = [n for k, n in names.items() if not getattr(p, k)]
    return "All systems powered." if not off else "Off: " + ", ".join(off) + "."


def q_assists(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    s = fl.settings
    items = [("coupled", s.ifcs_coupled), ("speed limiter", s.ifcs_speed_limiter),
             ("G safe", s.ifcs_g_safe), ("ESP", s.ifcs_esp),
             ("gravity compensation", s.ifcs_gravity_compensation),
             ("proximity assist", s.ifcs_proximity_assist), ("stability", s.ifcs_stability)]
    on = [n for n, a in items if a.enabled and a.active]
    off = [n for n, a in items if a.enabled and not a.active]
    out = []
    if on:
        out.append("On: " + ", ".join(on))
    if off:
        out.append("Off: " + ", ".join(off))
    return (". ".join(out) + ".") if out else "No flight assist data."


def q_boost(f):
    fl = _flight(f)
    if fl is None:
        return NOT_IN_SHIP
    b = fl.instruments.boost
    out = f"Boost reserves {pct(b.reserves)}"
    if b.critical:
        out += ", critical"
    return out + "."


_ANN_NAMES = {"pwr": "power", "wpn": "weapons", "thr": "thrusters", "shld": "shields",
              "cool": "cooling", "qdrv": "quantum drive", "radr": "radar",
              "prox": "proximity", "hit": "hit", "misl": "missile"}


def warnings(f) -> list[tuple[str, bool]]:
    """Active annunciators as (name, is_major)."""
    v = _vehicle(f)
    if v is None or not v.HasField("annunciators"):
        return []
    out = []
    for key, name in _ANN_NAMES.items():
        st = getattr(v.annunciators, key)
        if st in (ANN.ANNUNCIATOR_STATE_MAJOR_ON, ANN.ANNUNCIATOR_STATE_MAJOR_FLASHING):
            out.append((name, True))
        elif st in (ANN.ANNUNCIATOR_STATE_MINOR_ON, ANN.ANNUNCIATOR_STATE_MINOR_FLASHING):
            out.append((name, False))
    return out


def q_warnings(f):
    if _vehicle(f) is None:
        return NOT_IN_SHIP
    w = warnings(f)
    if not w:
        return "No warnings."
    return "Warnings: " + ", ".join(f"{n}{' major' if major else ''}" for n, major in w) + "."


def q_performance(f):
    if f is None:
        return NO_DATA
    if not f.game.HasField("debug"):
        return "Turn on Game Telemetry Debug Info in the game to get performance figures."
    d = f.game.debug
    out = f"{d.fps:.0f} frames per second"
    if d.HasField("network"):
        out += f", ping {d.network.ping_ms:.0f} milliseconds"
    if d.HasField("server"):
        out += f", server {d.server.fps:.0f} frames per second"
    return out + "."


def q_status(f):
    v = _vehicle(f)
    if v is None:
        return q_vitals(f) if _actor(f) is not None else NO_DATA
    parts = [v.name or "Ship"]
    if v.HasField("health"):
        parts.append(f"hull {round(v.health * 100)}")
    if v.HasField("shields"):
        parts.append(f"shields {round(v.shields.level * 100)}")
    fl = _flight(f)
    if fl is not None:
        parts.append(f"hydrogen {round(fl.instruments.hydrogen_fuel * 100)}")
        if fl.instruments.HasField("quantum_fuel"):
            parts.append(f"quantum {round(fl.instruments.quantum_fuel * 100)}")
    w = warnings(f)
    if w:
        parts.append("warnings: " + ", ".join(n for n, _ in w))
    return ", ".join(parts) + "."


QUERIES: dict[str, Callable] = {name: fn for name, fn in globals().items()
                                if name.startswith("q_") and callable(fn)}


def answer(query_id: str, frame) -> str:
    fn = QUERIES.get(query_id)
    if fn is None:
        return "I don't have that readout."
    if frame is None:
        return NO_DATA
    return fn(frame)
