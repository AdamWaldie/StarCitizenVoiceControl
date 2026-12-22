"""Intent resolution tests.

Phrases here are deliberately NOT copies of the examples in intents.toml, so
they test meaning-matching rather than lookup. Run against the real model2vec
embedder when installed (SCVC_EMBEDDER=model2vec) and always against the
dependency-free n-gram fallback.
"""

import os

import pytest

from scvc.intents import IntentEngine, make_embedder, _polarity, normalize
from scvc.telemetry import pb

D = pb.VehicleComponentDeploymentState

# (utterance, expected intent id, expected action or None for non-actions)
CASES = [
    ("drop the landing gear", "landing_gear", "v_deploy_landing_system"),
    ("gear up please", "landing_gear", "v_retract_landing_system"),
    ("wheels up", "landing_gear", "v_retract_landing_system"),
    ("could you lower our landing gear", "landing_gear", "v_deploy_landing_system"),
    ("kill the lights", "lights", "v_lights_off"),
    ("switch on the exterior lights", "lights", "v_lights_on"),
    ("shields down", "shield_power", "v_power_set_shields_off"),
    ("turn the shields back on", "shield_power", "v_power_set_shields_on"),
    ("go into decoupled", "decoupled", "v_ifcs_vector_decoupling_on"),
    ("switch off the speed limiter", "speed_limiter", "v_ifcs_speed_limiter_off"),
    ("ask the tower for landing", "atc_request", "v_atc_request"),
    ("we need a pad to land", "atc_request", "v_atc_request"),
    ("switch to nav", "master_nav", "v_master_mode_set_nav"),
    ("put us in combat mode", "master_scm", "v_master_mode_set_scm"),
    ("spool up the quantum drive", "quantum_engage", "v_toggle_qdrive_engagement"),
    ("lock the gimbals", "gimbals", "v_weapon_gimbals_state_set_locked"),
    ("open up the doors", "doors", "v_open_all_doors"),
    ("lock everything up", "door_locks", "v_lock_all_doors"),
    ("open my mobi glass", "mobiglas", "mobiglas"),
    ("do a charged ping", "ping_charged", "v_invoke_ping"),
    ("hail that ship", "hail", "v_target_hail"),
    ("power down the engines", "thruster_power", "v_power_set_thrusters_off"),
]

QUERIES = [
    ("how's our fuel looking", "q_fuel"),
    ("what's the shield strength", "q_shields"),
    ("how fast are we going", "q_speed"),
    ("how far until we get there", "q_quantum"),
    ("where are we right now", "q_location"),
    ("how much money have i got", "q_credits"),
    ("give me a sitrep", "q_status"),
    ("any warning lights on", "q_warnings"),
    ("how much hull do we have left", "q_hull"),
    ("what's my altitude above the ground", "q_altitude"),
]


def _embedders():
    out = [pytest.param("ngram", id="ngram")]
    if os.environ.get("SCVC_EMBEDDER", "auto") != "ngram":
        out.append(pytest.param("model2vec", id="model2vec"))
    return out


@pytest.fixture(scope="module", params=_embedders())
def engine(request):
    try:
        emb = make_embedder(request.param)
    except Exception as e:  # model2vec missing or offline
        pytest.skip(f"embedder {request.param} unavailable: {e}")
    return IntentEngine.load(embedder=emb)


@pytest.fixture(scope="module")
def semantic():
    """The real configuration: hand-written intents plus full API coverage."""
    try:
        e = IntentEngine.load(embedder=make_embedder("model2vec"))
    except Exception as ex:  # model2vec missing or offline
        pytest.skip(f"model2vec unavailable: {ex}")
    e.add_coverage()
    return e


# Paraphrase understanding needs the semantic model; the n-gram fallback is a
# degraded mode and is only held to the logic tests below.
@pytest.mark.parametrize("text,intent,action", CASES)
def test_commands(semantic, text, intent, action):
    engine = semantic
    r = engine.parse(text)
    assert (r.intent, r.action) == (intent, action), (text, r, engine.rank(text))


@pytest.mark.parametrize("text,intent", QUERIES)
def test_queries(semantic, text, intent):
    engine = semantic
    r = engine.parse(text, frame=pb.TelemetryStreamResponse())
    assert r.kind == "speak" and r.intent == intent, (text, r, engine.rank(text))


def _frame_gear(state):
    f = pb.TelemetryStreamResponse()
    f.vehicle.state.flight.state.gear = state
    return f


def test_gear_already_down(engine):
    r = engine.parse("gear down", _frame_gear(D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED))
    assert r.kind == "speak" and "already" in r.speech.lower()


def test_bare_device_reads_state(engine):
    r = engine.parse("landing gear", _frame_gear(D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED))
    assert r.kind == "speak" and r.action is None


def test_bare_device_never_acts_without_state(engine):
    assert engine.parse("landing gear").action is None


def test_toggle_uses_state_to_pick_direction(engine):
    r = engine.parse("toggle landing gear", _frame_gear(D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED))
    assert r.action == "v_retract_landing_system"


def test_toggle_without_state_toggles(engine):
    assert engine.parse("toggle landing gear").action == "v_toggle_landing_system"


def test_device_question_reads_state(engine):
    r = engine.parse("is my landing gear down", _frame_gear(D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_RETRACTED))
    assert r.kind == "speak" and r.speech == "Gear up."


def test_dangerous_needs_confirmation(engine):
    r = engine.parse("eject eject")
    assert r.kind == "confirm_needed" and r.action == "v_eject"


def test_self_destruct_never_resolves(engine):
    assert "v_self_destruct" not in engine.all_actions()
    assert engine.parse("self destruct the ship").action != "v_self_destruct"


def test_gibberish_is_rejected(engine):
    assert engine.parse("the quick brown fox jumps over the lazy dog").kind == "unknown"


def test_meta(engine):
    assert engine.parse("never mind").kind == "cancel"
    assert engine.parse("yes, confirmed").kind == "confirm"


@pytest.mark.parametrize("text,want", [
    ("gear up", False), ("gear down", True), ("power up the guns", True),
    ("turn off the lights", False), ("toggle the lights", None), ("lights", None),
])
def test_polarity(engine, text, want):
    it = engine.intents[engine.parse(text).intent]
    assert _polarity(normalize(text), it) is want


# --- phrasing rules -------------------------------------------------------------

@pytest.mark.parametrize("text,action", [
    ("can you lower the landing gear", "v_deploy_landing_system"),   # polite = command
    ("toggle decoupled mode", "v_ifcs_vector_decoupling_toggle"),     # toggle wins
    ("speed limiter up", "v_ifcs_speed_limiter_up"),                  # adjust, not on/off
    ("bump the limiter down", "v_ifcs_speed_limiter_down"),
    ("v toll on", "v_vtol_on"),                                       # STT spelling
])
def test_command_rules(semantic, text, action):
    r = semantic.parse(text)
    assert r.action == action, (text, r, semantic.rank(text))


@pytest.mark.parametrize("text", [
    "is the quantum drive ready",
    "decoupled mode status",
    "what are you flying tonight",
])
def test_questions_never_act(semantic, text):
    r = semantic.parse(text, frame=pb.TelemetryStreamResponse())
    assert r.action is None, (text, r, semantic.rank(text))


def test_normalize_fixes_stt_spellings():
    assert normalize("Open the mobi glass") == "open the mobiglas"
    assert normalize("Q T fuel") == "quantum fuel"
    assert normalize("use the third module") == "use the 3 module"


@pytest.mark.parametrize("text", [
    "honestly i would never fly decoupled near a station",
    "dude the guy in turret two fell asleep",
    "that mobiglas update broke my whole inventory yesterday",
    "who's flying the other ship",
])
def test_chatter_in_passing_does_not_act(semantic, text):
    r = semantic.parse(text, frame=pb.TelemetryStreamResponse())
    assert r.action is None, (text, r, semantic.rank(text))


def test_ok_at_the_end_is_not_filler(semantic):
    r = semantic.parse("are my weapons ok", frame=pb.TelemetryStreamResponse())
    assert r.kind == "speak" and r.intent == "q_weapons"


def test_command_verb_beats_question_word(semantic):
    assert semantic.parse("clear the peak g reading").action == "v_ifcs_reset_gmeter_max"


def test_strict_mode_needs_a_clearer_command(semantic):
    loose = "jettison the volatiles before they blow"   # verb-led: allowed a little extra
    assert semantic.parse(loose).kind == "confirm_needed"
    semantic.strict = True
    try:
        assert semantic.parse(loose).kind == "unknown"
        assert semantic.parse("gear down").action == "v_deploy_landing_system"
        r = semantic.parse("how much fuel", frame=pb.TelemetryStreamResponse())
        assert r.kind == "speak"                         # readouts unaffected
    finally:
        semantic.strict = False
