"""Full API coverage: every action reachable, every catalog field readable."""

import pytest

from scvc import catalog
from scvc.coverage import humanize, load_known_actions
from scvc.intents import IntentEngine, make_embedder
from scvc.mock_server import _initial_state


@pytest.fixture(scope="module")
def engine():
    try:
        e = IntentEngine.load(embedder=make_embedder("model2vec"))
    except Exception as ex:
        pytest.skip(f"model2vec unavailable: {ex}")
    e.add_coverage()
    return e


def test_every_offered_action_is_reachable_except_self_destruct():
    e = IntentEngine.load(embedder=make_embedder("ngram"))
    e.add_coverage()
    known = set(load_known_actions())
    assert len(known) == 191
    assert known - e.all_actions() == {"v_self_destruct"}


def test_live_action_list_replaces_baseline():
    e = IntentEngine.load(embedder=make_embedder("ngram"))
    e.add_coverage({"v_brand_new_action": {"category": "spaceship_new", "holdable": False}})
    assert "v_brand_new_action" in e.all_actions()
    assert "emote_bow" not in e.all_actions()          # not in that (fake) game build
    assert "v_lights_on" in e.all_actions()            # hand-written intents stay


def test_every_catalog_field_speaks_without_error():
    f = _initial_state()
    for field in catalog.load().values():
        out = catalog.say(field, f)
        assert out.endswith(".") and field.long_label.lower() in out.lower()


@pytest.mark.parametrize("field_id,want", [
    ("radar_alt", "Radar Altitude: 1,250 metres."),
    ("shield_back", "Back Shield: 40 percent."),
    ("gear", "Landing Gear: retracted."),
    ("ifcs_coupled", "Decoupled Flight Mode: off."),
    ("master_mode", "Master Mode: SCM."),
    ("is_landed", "Landed: in flight."),
    ("location_system", "Star System: Stanton."),
    ("intoxication", "Intoxication Level: sober."),
    ("uec", "UEC Balance: 125,400 credits."),
])
def test_catalog_formatting(field_id, want):
    assert catalog.say(catalog.load()[field_id], _initial_state()) == want


def test_inverted_field_state():
    f = _initial_state()
    dec = catalog.load()["ifcs_coupled"]
    assert catalog.as_bool(dec, f) is False             # coupled -> "decoupled" is off
    f.vehicle.state.flight.settings.ifcs_coupled.active = False
    assert catalog.as_bool(dec, f) is True


# Phrasings written for these tests, not taken from any example list.
@pytest.mark.parametrize("text,intent,action", [
    ("turn on cruise control", "d_ifcs_cruise", "v_ifcs_throttle_swap_mode"),
    ("focus the salvage beam to the left", "g_v_salvage_focus_left", "v_salvage_focus_left"),
    ("increase the scan focus", "g_v_inc_scan_focus_level", "v_inc_scan_focus_level"),
    ("turn the ifcs core off", "d_ifcs_core", "v_ifcs_core_off"),
    ("precision lines on", "d_wpn_prec_lines", "v_weapon_pip_prec_line_on"),
    ("open my personal inventory", "g_pc_pit_inventory", "pc_pit_inventory"),
    ("increase the tractor beam distance", "g_tractor_beam_vehicle_increase_distance",
     "tractor_beam_vehicle_increase_distance"),
    ("reset the salvage gimbal", "g_v_salvage_reset_gimbal", "v_salvage_reset_gimbal"),
    ("take a bow", "g_emote_bow", "emote_bow"),
])
def test_generated_actions(engine, text, intent, action):
    r = engine.parse(text, _initial_state())
    assert (r.intent, r.action) == (intent, action), (text, r, engine.rank(text))


@pytest.mark.parametrize("text,intent", [
    ("what is my heart rate", "f_heart_rate"),
    ("how hot is it outside", "f_ext_temp"),
    ("what does the radar altitude say", "f_radar_alt"),
    ("how is my front shield", "f_shield_front"),
    ("what star system are we in", "f_location_system"),
    ("are the coolers on", "f_pwr_coolers"),
    ("have i landed", "f_is_landed"),
    ("whats the quantum spool at", "f_qt_spool"),
    ("any packet loss", "f_packet_loss"),
])
def test_generated_readouts(engine, text, intent):
    r = engine.parse(text, _initial_state())
    assert r.kind == "speak" and r.intent == intent, (text, r, engine.rank(text))


def test_read_only_field_says_it_cannot_change(engine):
    r = engine.parse("turn on the advanced hud labels", _initial_state())
    assert r.action is None and r.speech.startswith("The game doesn't let me change that")


def test_humanize():
    assert humanize("v_mining_use_consumable1") == "mining use consumable 1"
    assert humanize("toggleEquipHelmet") == "helmet"
    assert humanize("v_ifcs_throttle_set_sticky") == "flight throttle set sticky"
