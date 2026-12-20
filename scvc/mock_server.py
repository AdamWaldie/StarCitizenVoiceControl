"""A stand-in for the game's telemetry service, for development and tests.

Implements the three RPCs of the official API with passphrase checking and a
tiny simulated ship that reacts to the actions this project sends.
Run it alone with:  python -m scvc.mock_server --port 2942 --passphrase test
"""

from __future__ import annotations

import argparse
import threading
import time
from concurrent import futures

import grpc

from .telemetry import pb, pb_grpc

D = pb.VehicleComponentDeploymentState
OK = pb.TriggerGameActionStatus.Value("TRIGGER_GAME_ACTION_STATUS_OK")
UNKNOWN = pb.TriggerGameActionStatus.Value("TRIGGER_GAME_ACTION_STATUS_UNKNOWN_ACTION")
HOLD_NOT_ALLOWED = pb.TriggerGameActionStatus.Value("TRIGGER_GAME_ACTION_STATUS_HOLD_NOT_ALLOWED")

HOLDABLE = {"v_invoke_ping", "v_scanning_trigger_scan", "v_ifcs_speed_limiter_up",
            "v_ifcs_speed_limiter_down", "foip_viewownplayer"}


def _initial_state():
    f = pb.TelemetryStreamResponse()
    f.game.state = pb.GameState.Value("GAME_STATE_IN_GAME")
    a = f.actor
    a.state.locomotion = pb.ActorLocomotionState.Value("ACTOR_LOCOMOTION_STATE_SEATED")
    a.state.crew_role = pb.ActorCrewRole.Value("ACTOR_CREW_ROLE_PILOT")
    a.state.uec_balance = 125_400
    a.state.player_name = "MockPilot"
    loc = a.state.location
    for i, n in (("stanton", "Stanton"), ("hurston", "Hurston"), ("lorville", "Lorville")):
        loc.hierarchy.add(id=i, display_name=n)
    loc.armistice_zone = True
    for g, cur in ((a.vitals.health, 100), (a.vitals.oxygen, 100), (a.vitals.hunger, 80), (a.vitals.thirst, 70)):
        g.current, g.max = cur, 100
    a.vitals.body_temperature.current, a.vitals.body_temperature.max = 37, 42
    a.environment.breathable_atmosphere = True
    v = f.vehicle.state
    v.name, v.manufacturer = "Mock Cutlass", "Drake"
    v.type = pb.VehicleType.Value("VEHICLE_TYPE_SPACESHIP")
    v.health = 0.92
    v.shields.level = 0.81
    v.shields.faces.extend([0.9, 0.4, 0.85, 0.85])
    v.power.powerplants = v.power.engines = v.power.weapons = True
    v.power.coolers = v.power.life_support = v.power.shield_generators = True
    v.power.sensors = True
    v.master_mode.mode = pb.VehicleMasterMode.Value("VEHICLE_MASTER_MODE_SCM")
    v.quantum_travel.state = pb.QuantumTravelState.Value("QUANTUM_TRAVEL_STATE_IDLE")
    fl = v.flight
    fl.state.is_landed = False
    fl.state.gear = D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_RETRACTED
    fl.instruments.speed = 143.0
    fl.instruments.hydrogen_fuel = 0.64
    fl.instruments.quantum_fuel = 0.88
    fl.instruments.radar_altitude = 1250
    fl.instruments.heading = 87
    fl.instruments.boost.reserves = 0.9
    s = fl.settings
    for av in (s.ifcs_coupled, s.ifcs_esp, s.ifcs_g_safe, s.ifcs_speed_limiter,
               s.ifcs_gravity_compensation, s.ifcs_proximity_assist, s.ifcs_stability):
        av.enabled, av.active = True, True
    s.ifcs_esp.active = False
    f.weapons.settings.gimbals_locked = False
    return f


class MockGame(pb_grpc.GameTelemetryServiceServicer):
    def __init__(self, passphrase: str = "test", interval: float = 0.05):
        self.passphrase = passphrase
        self.interval = interval
        self.frame = _initial_state()
        self.triggered: list[tuple[str, int]] = []
        self._lock = threading.Lock()
        self._seq = 0

    def _auth(self, context) -> None:
        md = dict(context.invocation_metadata())
        if md.get("authorization") != f"Bearer {self.passphrase}":
            context.abort(grpc.StatusCode.UNAUTHENTICATED, "bad passphrase")

    def TelemetryStream(self, request, context):
        self._auth(context)
        while context.is_active():
            with self._lock:
                self._seq += 1
                self.frame.header.sequence = self._seq
                self.frame.header.game_time_unix_ms = int(time.time() * 1000)
                out = pb.TelemetryStreamResponse()
                out.CopyFrom(self.frame)
            yield out
            time.sleep(self.interval)

    def ListTriggerableActions(self, request, context):
        self._auth(context)
        from .coverage import load_known_actions
        known = load_known_actions()  # what the real game advertised in PTU 5.0.205
        return pb.ListTriggerableActionsResponse(actions=[
            pb.TriggerableAction(action_name=n, category=v["category"], holdable=v["holdable"])
            for n, v in sorted(known.items())])

    def TriggerGameAction(self, request, context):
        self._auth(context)
        name, hold = request.action_name, request.hold_ms
        if hold and name not in HOLDABLE:
            return pb.TriggerGameActionResponse(status=HOLD_NOT_ALLOWED)
        with self._lock:
            self.triggered.append((name, hold))
            known = self._apply(name)
        return pb.TriggerGameActionResponse(status=OK if known else UNKNOWN)

    def _apply(self, name: str) -> bool:
        if name == "v_self_destruct":
            return False
        v = self.frame.vehicle.state
        fl = v.flight
        gear = {"v_deploy_landing_system": True, "v_retract_landing_system": False,
                "v_toggle_landing_system": fl.state.gear != D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED}
        if name in gear:
            fl.state.gear = (D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_DEPLOYED if gear[name]
                             else D.VEHICLE_COMPONENT_DEPLOYMENT_STATE_RETRACTED)
        elif name in ("v_lights_on", "v_lights_off", "v_lights"):
            v.lights_enabled = {"v_lights_on": True, "v_lights_off": False}.get(name, not v.lights_enabled)
        elif name.startswith("v_power_set_shields") or name == "v_power_toggle_shields":
            v.power.shield_generators = name.endswith("_on") if "set" in name else not v.power.shield_generators
        elif name.startswith("v_ifcs_vector_decoupling"):
            c = fl.settings.ifcs_coupled
            c.active = {"v_ifcs_vector_decoupling_on": False,
                        "v_ifcs_vector_decoupling_off": True}.get(name, not c.active)
        return True


def serve(port: int = 0, passphrase: str = "test", interval: float = 0.05):
    """Start a mock game server. Returns (server, servicer, bound_port)."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8))
    game = MockGame(passphrase, interval)
    pb_grpc.add_GameTelemetryServiceServicer_to_server(game, server)
    bound = server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    return server, game, bound


def main() -> None:
    ap = argparse.ArgumentParser(description="Mock Star Citizen telemetry service")
    ap.add_argument("--port", type=int, default=2942)
    ap.add_argument("--passphrase", default="test")
    a = ap.parse_args()
    server, _, port = serve(a.port, a.passphrase)
    print(f"mock game telemetry on 127.0.0.1:{port}, passphrase {a.passphrase!r}")
    server.wait_for_termination()


if __name__ == "__main__":
    main()
