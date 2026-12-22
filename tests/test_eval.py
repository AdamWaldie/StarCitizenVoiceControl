"""Phrasing regression guard on the independent evaluation set.

tests/data/eval_set.json was written separately from the intent examples, by a
writer who saw only the list of commands and readouts, not the code. "dev" and
then "test" were used for tuning; "fresh" was written later by a second writer
and has since been tuned on too; "fresh2", from a third writer, has not been
tuned on (only the names of the actions its chatter set off were looked at).
The floors sit a little below the measured scores, so a change that makes
understanding noticeably worse fails here.
"""

import json
from pathlib import Path

import pytest

from scvc.evaluate import evaluate
from scvc.intents import IntentEngine, make_embedder

DATA = Path(__file__).parent / "data" / "eval_set.json"

# split: (minimum accuracy, most chatter items allowed to act)
FLOORS = {"dev": (0.98, 0), "test": (0.98, 0), "fresh": (0.97, 1), "fresh2": (0.86, 14)}


@pytest.fixture(scope="module")
def engine():
    try:
        e = IntentEngine.load(embedder=make_embedder("model2vec"))
    except Exception as ex:
        pytest.skip(f"model2vec unavailable: {ex}")
    e.add_coverage()
    return e


@pytest.mark.parametrize("split", sorted(FLOORS))
def test_understanding_floor(engine, split):
    items = [i for i in json.loads(DATA.read_text(encoding="utf-8")) if i["split"] == split]
    stats = evaluate(engine, items)
    floor, max_false = FLOORS[split]
    acc = stats["ok"] / stats["n"]
    misses = [m[0]["text"] for m in stats["misses"]][:15]
    assert acc >= floor, f"{split}: {acc:.1%} < {floor:.0%}; e.g. {misses}"
    assert stats["false_accepts"] <= max_false, f"{split}: acted on chatter {stats['false_accepts']} times"


def test_strict_mode_trades_recall_for_fewer_chatter_actions(engine):
    items = [i for i in json.loads(DATA.read_text(encoding="utf-8")) if i["split"] == "fresh2"]
    engine.strict = True
    try:
        stats = evaluate(engine, items)
    finally:
        engine.strict = False
    acted = sum(1 for it, r in stats["misses"]
                if it["expect"] == "unknown" and r.kind in ("action", "confirm_needed"))
    assert acted <= 2 and stats["ok"] / stats["n"] >= 0.85
