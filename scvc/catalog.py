"""Every telemetry field, readable by voice, from CIG's own field catalog.

``scvc/proto/fields.toml`` is the official SDK catalog that the Telemetry
Viewer and StarDeck use: a stable id, a human name, a unit, display rules and,
for fields that an action mirrors, that action. This module reads any catalog
field from a frame and says it as a short sentence, so every field the game
reports can be asked about by name ("what's the radar altitude", "heart rate")
without hand-written code per field.
"""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from .telemetry import PROTO_ROOT, pb

CATALOG = PROTO_ROOT / "fields.toml"

# Not useful spoken: force feedback is "not filled yet" per CIG's docs.
_SKIP_PREFIXES = ("ff_",)

# Catalog words are sized for 72 px Stream Deck keys; some read badly aloud.
_SPOKEN_BOOL = {"is_landed": ("landed", "in flight"), "armistice_zone": ("yes", "no")}
_ACRONYMS = {"scm": "SCM", "nav": "NAV", "eva": "EVA", "vtol": "VTOL", "atc": "ATC"}

_UNITS = {"m": "metres", "m/s": "metres per second", "km/h": "kilometres per hour",
          "°": "degrees", "°C": "degrees", "%": "percent", "G": "G", "BPM": "beats per minute",
          "hPa": "hectopascals", "kg/m³": "kilograms per cubic metre", "ms": "milliseconds",
          "s": "seconds", "fps": "frames per second", "MB": "megabytes", "aUEC": "credits"}


@dataclass
class Field:
    id: str
    long_label: str
    kind: str
    path: str | None = None
    extract: str | None = None
    unit: str = ""
    precision: int | None = None
    transform: dict | None = None
    words: dict | None = None
    levels: list | None = None
    zero_sentinel: str | None = None
    sentinel: dict | None = None
    summarize: object = None
    access: object = "ReadOnly"

    @property
    def toggle_action(self) -> str | None:
        a = self.access
        if isinstance(a, dict) and "Toggle" in a:
            t = a["Toggle"]
            return t if isinstance(t, str) else t.get("action")
        return None

    @property
    def inverted(self) -> bool:
        a = self.access
        return isinstance(a, dict) and isinstance(a.get("Toggle"), dict) and a["Toggle"].get("invert", False)


def load(path: Path = CATALOG) -> dict[str, Field]:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)["field"]
    known = set(Field.__dataclass_fields__)
    out = {}
    for f in raw:
        if f["id"].startswith(_SKIP_PREFIXES):
            continue
        out[f["id"]] = Field(**{k: v for k, v in f.items() if k in known})
    return out


# ------------------------------------------------------------------ reading --
_MISSING = object()


def _walk(msg, path: str):
    """Follow a.b.c from the frame; _MISSING if any part isn't present."""
    cur = msg
    for name in path.split("."):
        fd = cur.DESCRIPTOR.fields_by_name.get(name)
        if fd is None:
            return _MISSING
        if fd.has_presence and not cur.HasField(name):
            return _MISSING
        cur = getattr(cur, name)
    return cur


def read(field: Field, frame):
    """Raw value of a catalog field, or None when the frame doesn't carry it."""
    if frame is None:
        return None
    if field.path:
        v = _walk(frame, field.path)
        return None if v is _MISSING else v
    return _extract(field.extract or "", frame)


def _extract(spec: str, f):
    name, _, arg = spec.partition("(")
    arg = arg.rstrip(")")
    v = f.vehicle.state if f.HasField("vehicle") else None
    if name == "ShieldFace":
        if v is None or not v.HasField("shields"):
            return None
        idx = ["FRONT", "BACK", "LEFT", "RIGHT"].index(arg)
        faces = v.shields.faces
        if len(faces) == 4 or (len(faces) == 2 and idx < 2):
            return faces[idx]
        return None
    if name.startswith("Location"):
        if not f.HasField("actor") or not f.actor.state.HasField("location"):
            return None
        loc = f.actor.state.location
        if name == "LocationJurisdiction":
            return loc.jurisdiction.display_name if loc.HasField("jurisdiction") else None
        names = [h.display_name for h in loc.hierarchy if h.display_name]
        if not names:
            return None
        return names[0] if name == "LocationSystem" else names[-1]
    if name == "CountermeasureAmount":
        if not f.HasField("weapons"):
            return None
        want = pb.Countermeasures.CountermeasureType.Value(f"COUNTERMEASURE_TYPE_{arg}")
        return sum(c.amount for c in f.weapons.countermeasures if c.type == want)
    if name in ("ReadyWeaponCount", "TotalWeaponCount"):
        if not f.HasField("weapons"):
            return None
        ws = f.weapons.weapons
        return sum(w.ready_to_fire for w in ws) if name.startswith("Ready") else len(ws)
    if name == "ActivePresetName":
        return f.weapons.preset_name if f.HasField("weapons") else None
    if name == "AllPowerOn":
        if v is None or not v.HasField("power"):
            return None
        p = v.power
        return all((p.powerplants, p.engines, p.coolers, p.life_support))
    if name == "FirstPresent":
        for path in (s.strip() for s in arg.split(",")):
            if path.startswith("turret") and not f.HasField("turret"):
                continue
            val = _walk(f, path)
            if val is not _MISSING:
                return val
        return None
    return None


def as_bool(field: Field, frame) -> bool | None:
    """On/off view of a field (for device state). Honours the catalog's invert flag."""
    v = read(field, frame)
    if v is None:
        return None
    if hasattr(v, "enabled") and hasattr(v, "active"):  # Availability
        if not v.enabled:
            return None
        b = v.active
    elif isinstance(v, bool):
        b = v
    elif isinstance(v, int) and field.kind == "Enum":
        word = _enum_name(field, v)
        if word in ("deployed", "deploying", "opened", "locked"):
            b = True
        elif word in ("retracted", "retracting", "closed", "unlocked"):
            b = False
        else:
            return None
    else:
        return None
    return (not b) if field.inverted else b


# ----------------------------------------------------------------- speaking --
def _field_descriptor(field: Field):
    if not field.path:
        return None
    cur = pb.TelemetryStreamResponse.DESCRIPTOR
    fd = None
    for name in field.path.split("."):
        fd = cur.fields_by_name.get(name) if cur is not None else None
        if fd is None:
            return None
        cur = fd.message_type
    return fd


def _enum_name(field: Field, number: int) -> str:
    fd = _field_descriptor(field)
    if fd is None or fd.enum_type is None:
        return str(number)
    ev = fd.enum_type.values_by_number.get(number)
    if ev is None:
        return "unknown"
    prefix = _common_prefix([x.name for x in fd.enum_type.values])
    short = ev.name[len(prefix):]
    if field.words and short in field.words:
        return str(field.words[short]).lower()
    word = short.replace("_", " ").lower()
    word = " ".join(_ACRONYMS.get(w, w) for w in word.split())
    return "unknown" if word == "unspecified" else word


def _common_prefix(names: list[str]) -> str:
    """Longest shared WORD prefix, e.g. VEHICLE_MASTER_MODE_ for that enum."""
    parts = [n.split("_") for n in names]
    out = []
    for words in zip(*parts):
        if len(set(words)) != 1:
            break
        out.append(words[0])
    if out and len(out) == min(len(p) for p in parts):
        out.pop()  # never swallow a whole value name
    return "_".join(out) + "_" if out else ""


def _num(x: float, precision: int | None) -> str:
    if not precision or abs(x) >= 100:
        return f"{round(x):,}"
    return f"{x:,.1f}".rstrip("0").rstrip(".")


def spoken_value(field: Field, frame) -> str | None:
    """The value as words ("1,250 metres", "deployed"), or None if not available."""
    v = read(field, frame)
    if v is None:
        return None
    if hasattr(v, "enabled") and hasattr(v, "active"):  # Availability tri-state
        if not v.enabled:
            return "not installed"
        return "on" if v.active != field.inverted else "off"
    if hasattr(v, "current") and hasattr(v, "max"):  # Gauge
        if v.max <= 0:
            return None
        if field.unit in ("%", ""):
            return f"{round(v.current / v.max * 100)} percent"
        return f"{_num(v.current, 1)} {_UNITS.get(field.unit, field.unit)}"
    if isinstance(v, bool):
        if field.id in _SPOKEN_BOOL:
            return _SPOKEN_BOOL[field.id][0 if v else 1]
        if field.words:
            return str(field.words["on"] if v else field.words["off"]).lower()
        return "yes" if v else "no"
    if isinstance(v, str):
        return v or None
    if field.kind == "Enum" and isinstance(v, int):
        return _enum_name(field, v)
    # numbers
    if field.zero_sentinel and v == 0:
        return None
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if field.sentinel and "abs_ge" in field.sentinel and abs(v) >= field.sentinel["abs_ge"]:
        return None
    if field.levels:
        return str(field.levels[max(0, min(int(v), len(field.levels) - 1))]).lower()
    if field.kind == "Ratio01":
        return f"{round(v * 100)} percent"
    if field.summarize == "duration":
        s = max(0, math.ceil(v))
        return f"{s // 60} minutes {s % 60} seconds" if s >= 60 else f"{s} seconds"
    if field.summarize == "distance":
        m = max(0.0, v)
        if m >= 1e9:
            return f"{m / 1e9:.1f} million kilometres"
        return f"{m / 1000:,.1f} kilometres" if m >= 1000 else f"{m:.0f} metres"
    if field.transform and "multiply" in field.transform:
        v = v * field.transform["multiply"]
    unit = _UNITS.get(field.unit, field.unit)
    return f"{_num(v, field.precision)} {unit}".strip()


def say(field: Field, frame) -> str:
    val = spoken_value(field, frame)
    if val is None:
        return f"No {field.long_label.lower()} reading right now."
    return f"{field.long_label}: {val}."


def query_examples(field: Field) -> list[str]:
    label = field.long_label.lower().replace("(", "").replace(")", "")
    return [label, f"what's the {label}", f"{label} reading", f"check {label}"]
