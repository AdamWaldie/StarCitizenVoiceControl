"""Measure how well spoken phrasings are understood.

    python -m scvc.evaluate tests/data/eval_set.json [--split dev] [--show]

The file is a JSON list of {"text", "intent", "expect", "split"} where expect is
the game action that must be sent, "speak" (a readout from that intent),
"confirm" / "cancel" / "repeat", or "unknown" (must NOT act: chatter, banter).
Every item is scored on the final outcome, exactly as the service would act,
with no ship state known (so bare toggles resolve to the toggle action).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict


# A summary readout and the catalog field it is built from answer the same
# question, so either is right.
_SAME_ANSWER = [
    {"q_shields", "f_shields"}, {"q_crimestat", "f_crime_stat"}, {"q_oxygen", "f_oxygen"},
    {"q_fuel", "f_h2_fuel"}, {"q_quantum_fuel", "f_qt_fuel"}, {"q_hull", "f_hull"},
    {"q_speed", "f_speed"}, {"q_heading", "f_heading"}, {"q_credits", "f_uec"},
    {"q_boost", "f_boost_reserves"}, {"q_altitude", "f_alt", "f_radar_alt"},
    {"q_location", "f_location", "f_jurisdiction", "f_location_system"}, {"q_vitals", "f_health"},
    {"transform", "f_transformation"}, {"q_quantum", "f_qt_spool"}, {"thruster_power", "f_pwr_engines"},
    {"night_vision", "f_flight_light_amp", "f_light_amp"}, {"advanced_hud", "f_hud_adv_scm"},
    {"q_countermeasures", "f_wpn_decoys", "f_wpn_noise"}, {"q_performance", "f_fps"},
    {"q_quantum", "f_qt_state", "f_qt_eta", "f_qt_dist"},
]


def _equivalents(engine) -> dict[str, set[str]]:
    eq: dict[str, set[str]] = defaultdict(set)
    for group in _SAME_ANSWER:
        for i in group:
            eq[i] |= group
    # a device's state question <-> the catalog field mirroring its toggle action
    from .catalog import load
    by_action = {f.toggle_action: f"f_{f.id}" for f in load().values() if f.toggle_action}
    for it in engine.intents.values():
        if it.kind == "device":
            for a in it.actions():
                if a in by_action:
                    eq[it.id].add(by_action[a])
                    eq[by_action[a]].add(it.id)
    return eq


def score(engine, item, eq=None) -> tuple[bool, object]:
    r = engine.parse(item["text"], None)
    exp = item["expect"]
    if exp == "unknown":
        ok = r.kind == "unknown"
    elif exp == "speak":
        ok = r.kind == "speak" and (r.intent == item["intent"]
                                    or r.intent in (eq or {}).get(item["intent"], ()))
    elif exp in ("confirm", "cancel", "repeat"):
        ok = r.kind == exp
    else:
        ok = r.kind in ("action", "confirm_needed") and r.action == exp
        it = engine.intents.get(item["intent"])
        if not ok and it is not None and it.kind == "device" and exp == it.toggle \
                and r.kind == "speak" and r.intent == it.id and _bare(item["text"], it):
            ok = True   # a name on its own reads the state by design
        if not ok and it is not None and it.kind == "device" and exp == it.toggle \
                and r.action in (it.on, it.off) and not _bare(item["text"], it):
            ok = True   # "lag pips" may set lag directly instead of toggling
    return ok, r


def _bare(text, it) -> bool:
    from .intents import _TOGGLE, _polarity, normalize
    norm = normalize(text)
    return not set(norm.split()) & _TOGGLE and _polarity(norm, it) is None


def evaluate(engine, items) -> dict:
    stats: dict = {"n": 0, "ok": 0, "by_kind": defaultdict(Counter), "misses": [],
                   "false_accepts": 0, "negatives": 0, "rejected_positives": 0}
    eq = _equivalents(engine)
    for it in items:
        ok, r = score(engine, it, eq)
        neg = it["expect"] == "unknown"
        stats["n"] += 1
        stats["ok"] += ok
        if neg:
            kind = "negative"
        else:
            kind = engine.intents[it["intent"]].kind if it["intent"] in engine.intents else "?"
        stats["by_kind"][kind]["n"] += 1
        stats["by_kind"][kind]["ok"] += ok
        if neg:
            stats["negatives"] += 1
            stats["false_accepts"] += (r.kind != "unknown")
        elif r.kind == "unknown":
            stats["rejected_positives"] += 1
        if not ok:
            stats["misses"].append((it, r))
    return stats


def report(stats, show: bool = False, out=sys.stdout) -> None:
    n, ok = stats["n"], stats["ok"]
    print(f"overall {ok}/{n} = {ok / max(n, 1):.1%}", file=out)
    for kind, c in sorted(stats["by_kind"].items()):
        print(f"  {kind:9s} {c['ok']:4d}/{c['n']:<4d} {c['ok'] / max(c['n'], 1):.1%}", file=out)
    pos = n - stats["negatives"]
    print(f"  acted on chatter (false accepts): {stats['false_accepts']}/{stats['negatives']}", file=out)
    print(f"  'say again' on real commands:     {stats['rejected_positives']}/{pos}", file=out)
    if show:
        for it, r in stats["misses"]:
            got = r.action or (f"{r.kind}:{r.intent}" if r.intent else r.kind)
            print(f"  MISS {r.score:.2f} {it['text']!r}\n       want {it['intent']} -> {it['expect']}, got {got}",
                  file=out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--split", help="only items of this split (dev / test)")
    ap.add_argument("--show", action="store_true", help="list every miss")
    ap.add_argument("--embedder", default="auto")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--strict", action="store_true", help="score with strict mode on")
    a = ap.parse_args(argv)
    from .intents import IntentEngine, make_embedder
    engine = IntentEngine.load(embedder=make_embedder(a.embedder))
    engine.add_coverage()
    if a.threshold is not None:
        engine.threshold = a.threshold
    engine.strict = a.strict
    with open(a.file, encoding="utf-8") as fh:
        items = json.load(fh)
    if a.split:
        items = [i for i in items if i.get("split") == a.split]
    report(evaluate(engine, items), show=a.show)
    return 0


if __name__ == "__main__":
    sys.exit(main())
