"""Generate voice intents for everything the API offers that isn't hand-written.

Two sources, so nothing the game offers is out of reach by voice:

* the official field catalog: one readout per telemetry field, and an on/off
  device for each field that a game action mirrors (cruise control, IFCS core,
  weapon pip settings...);
* the game's action list (live from ``ListTriggerableActions``, or the bundled
  baseline before the game connects): every remaining action becomes an intent
  phrased from its name; ``x_on / x_off / x_toggle`` families become one device.

Generated intents carry a small score penalty, so a hand-written intent always
wins a near tie.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

from . import catalog
from .intents import BLOCKED_ACTIONS, Intent

KNOWN_ACTIONS = Path(__file__).parent / "data" / "known_actions.toml"

FIELD_BIAS = -0.04
DEVICE_BIAS = -0.02
ACTION_BIAS = -0.03

# How action-name fragments are said aloud.
_WORDS = {
    "v": "", "ifcs": "flight", "qdrive": "quantum drive", "atc": "atc", "vtol": "vtol",
    "gsafe": "g safe", "gforce": "g force", "gmeter": "g meter", "esp": "esp", "pip": "pip", "pips": "pips",
    "ui": "ui", "prec": "precision", "inc": "increase", "dec": "decrease", "foip": "voice comms",
    "hmd": "VR", "headtrack": "head tracking", "mobiglas": "mobiglas", "pc": "",
    "pit": "personal", "toggleequiphelmet": "helmet", "ptu": "", "cyclechannel": "cycle channel",
    "viewownplayer": "view my own face", "recenter": "recenter", "starmap": "star map",
    "lag": "lag", "combination": "", "type": "", "set": "set", "state": "",
}


# Everyday ways to ask for fields whose catalog names are terse.
FIELD_ALIASES = {
    "ext_temp": ["how hot is it outside", "how cold is it out there", "outside temperature"],
    "intoxication": ["am i drunk", "how intoxicated am i"],
    "body_temp": ["am i too hot", "am i freezing"],
    "heart_rate": ["what's my pulse", "heartbeat", "how fast is my heart going", "bpm"],
    "g_current": ["how many g's am i pulling", "g load", "g force", "how many g right now"],
    "pwr_engines": ["are the engines on", "engines powered", "engine status", "engine power status"],
    "pwr_gravity_gen": ["artificial gravity", "grav gen"],
    "ifcs_coupled": ["coupled mode", "coupling", "am i coupled"],
    "armistice_zone": ["am i in armistice", "is this a no fire zone", "armistice zone"],
    "is_landed": ["are we on the ground", "have we landed", "did we touch down"],
    "boost_output": ["boost output", "how much boost output"],
    "boost_critical": ["is boost critical", "critically low boost"],
    "ann_prox": ["proximity warning", "proximity alarm"],
    "qt_spool": ["is quantum spooled", "quantum spooled up"],
    "veh_class": ["ship class", "what class of ship", "what kind of ship is this", "what kind of vehicle"],
    "veh_type": ["vehicle type", "what type of vehicle"],
    "wpn_preset_name": ["loadout preset", "which weapon preset", "what preset am i on"],
    "gear": ["undercarriage", "is the undercarriage down"],
    "pwr_sensors": ["sensor power", "are sensors powered"],
    "wpn_stagger": ["is stagger fire set"],
    "flight_light_amp": ["cockpit night vision"],
    "vsi": ["how fast are we climbing", "rate of descent", "sink rate"],
    "qt_dest": ["quantum destination", "what's the quantum target", "quantum route", "where are we jumping to"],
    "seat_name": ["which seat am i in"],
    "veh_name": ["what ship am i in", "which ship is this"],
    "ambient_radiation": ["radiation level", "is there radiation here"],
    "breathable": ["can i take my helmet off"],
    "pressure": ["air pressure"],
    "packet_loss": ["is my connection dropping packets"],
    "wpn_decoys": ["how many decoys", "how many flares"],
    "wpn_noise": ["how much noise countermeasure"],
}

# Fields whose "on"/"off" are separate set actions rather than *_on/*_off.
DEVICE_SETTERS = {
    "wpn_single_pip": ("v_weapon_pip_combination_type_set_single",
                       "v_weapon_pip_combination_type_set_combined_weapon_group"),
    "wpn_lag_pip": ("v_weapon_pip_set_lag", "v_weapon_pip_set_lead"),
}
DEVICE_WORDS = {   # (on words, off words)
    "wpn_single_pip": (["single", "individual"], ["combined", "grouped", "group"]),
    "wpn_lag_pip": (["lag"], ["lead"]),
}
DEVICE_ALIASES = {
    "wpn_single_pip": ["single pips", "pip mode single", "individual pips per gun"],
    "wpn_lag_pip": ["lag pips", "lead pips"],
}

# Extra phrasings for generated actions, keyed by action name or on/off/toggle stem.
ACTION_ALIASES = {
    "v_mining_use_consumable1": ["use mining module 1", "activate module 1", "fire mining gadget 1"],
    "v_mining_use_consumable2": ["use mining module 2", "activate module 2", "fire mining gadget 2"],
    "v_mining_use_consumable3": ["use mining module 3", "activate module 3", "fire mining gadget 3"],
    "v_toggle_mining_laser_type": ["switch laser between fracture and extraction", "fracture or extraction",
                                   "change laser between fracture and extraction"],
    "v_ifcs_reset_gmeter_max": ["reset peak g", "clear max g"],
    "emote_clap": ["applause", "clap hands"],
    "emote_bow": ["take a bow"],
    "hmd_recenter": ["recenter vr", "recenter the vr headset", "reset vr view"],
    "v_salvage_reset_gimbal": ["recenter the salvage heads", "center salvage gimbal"],
    "emote_chicken": ["chicken dance"],
    "v_enter_remote_turret_1": ["turret 1", "jump into turret 1", "man turret 1"],
    "v_enter_remote_turret_2": ["turret 2", "jump into turret 2", "man turret 2"],
    "v_enter_remote_turret_3": ["turret 3", "jump into turret 3", "man turret 3"],
    "emote_cry": ["cry", "weep", "start crying"],
    "emote_gasp": ["gasp in surprise", "shocked gasp"],
    "emote_threaten": ["look menacing", "threaten them"],
    "emote_flex": ["flex", "flex my arms"],
    "emote_cheer": ["cheer", "victory cheer"],
    "emote_wait": ["signal to wait", "hold on gesture"],
    "emote_come": ["come here gesture", "beckon", "come over here", "wave them over"],
    "emote_bored": ["act bored", "look bored"],
}


def humanize(action: str) -> str:
    if action == "toggleEquipHelmet":
        return "helmet"
    action = re.sub(r"(?<=[a-z])(\d)", r" \1", action)  # consumable1 -> consumable 1
    parts = re.split(r"[_\s]+", action.lower())
    words = [_WORDS.get(p, p) for p in parts]
    return re.sub(r"\s+", " ", " ".join(w for w in words if w)).strip()


def load_known_actions(path: Path = KNOWN_ACTIONS) -> dict[str, dict]:
    """Baseline {action: {"category": str, "holdable": bool}}."""
    with open(path, "rb") as fh:
        data = tomllib.load(fh)
    hold = set(data.pop("holdable", []))
    return {name: {"category": cat, "holdable": name in hold}
            for cat, names in data.items() for name in names}


def generate(curated: list[Intent], actions: dict[str, dict] | None = None,
             fields: dict[str, catalog.Field] | None = None) -> list[Intent]:
    fields = fields if fields is not None else catalog.load()
    actions = actions if actions is not None else load_known_actions()
    covered = set().union(*(i.actions() for i in curated)) | BLOCKED_ACTIONS
    out: list[Intent] = []

    # 1. a readout for every catalog field
    for f in fields.values():
        out.append(Intent(id=f"f_{f.id}", kind="field", field=f.id, bias=FIELD_BIAS,
                          examples=catalog.query_examples(f) + FIELD_ALIASES.get(f.id, [])))

    # 2. a device for every field an action mirrors, unless hand-written already
    for f in fields.values():
        tog = f.toggle_action
        if not tog or tog in covered or (actions and tog not in actions):
            continue
        stem = tog[: -len("_toggle")] if tog.endswith("_toggle") else None
        on = f"{stem}_on" if stem and f"{stem}_on" in actions else None
        off = f"{stem}_off" if stem and f"{stem}_off" in actions else None
        if f.id in DEVICE_SETTERS:
            on, off = (a if a in actions else None for a in DEVICE_SETTERS[f.id])
        label = f.long_label.lower().replace("(", "").replace(")", "")
        out.append(Intent(
            id=f"d_{f.id}", kind="device", toggle=tog, on=on, off=off,
            state=f"field:{f.id}", bias=DEVICE_BIAS,
            on_say=f"{f.long_label} on", off_say=f"{f.long_label} off",
            examples=[label, f"{label} on", f"turn off {label}", f"toggle {label}",
                      f"is {label} on"] + DEVICE_ALIASES.get(f.id, []),
            on_words=set(DEVICE_WORDS.get(f.id, ([], []))[0]),
            off_words=set(DEVICE_WORDS.get(f.id, ([], []))[1])))
        covered |= {a for a in (tog, on, off) if a}

    # 3. every remaining game action
    remaining = sorted(a for a in actions if a not in covered)
    families: dict[str, dict[str, str]] = {}
    singles = []
    for a in remaining:
        m = re.match(r"(.+)_(on|off|toggle)$", a)
        if m:
            families.setdefault(m.group(1), {})[m.group(2)] = a
        else:
            singles.append(a)
    for stem, fam in families.items():
        if len(fam) == 1:
            singles.extend(fam.values())
            continue
        name = humanize(stem)
        out.append(Intent(
            id=f"g_{stem}", kind="device", on=fam.get("on"), off=fam.get("off"),
            toggle=fam.get("toggle"), bias=DEVICE_BIAS,
            on_say=f"{name.capitalize()} on", off_say=f"{name.capitalize()} off",
            examples=[name, f"{name} on", f"{name} off", f"toggle {name}"]
            + ACTION_ALIASES.get(stem, [])))
    for a in sorted(singles):
        name = humanize(a)
        if not name:
            continue
        examples = [name]
        if a.startswith("emote_"):
            examples += [f"emote {name}", f"do the {name} emote", f"{name} gesture"]
        else:
            cat = humanize(actions[a].get("category", "").replace("spaceship_", ""))
            if cat and cat not in name:
                examples.append(f"{cat} {name}")
        examples += ACTION_ALIASES.get(a, [])
        say = re.sub(r"^toggle |\btoggle\b", "", name).strip()
        out.append(Intent(id=f"g_{a}", kind="action", action=a, bias=ACTION_BIAS,
                          say=say[:1].upper() + say[1:] if not a.startswith("emote_") else "",
                          examples=examples))
    return out
