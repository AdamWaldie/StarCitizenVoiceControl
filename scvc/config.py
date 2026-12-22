"""Settings, read from a TOML file. See config.example.toml for every key."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path


@dataclass
class Config:
    # game connection
    host: str = "127.0.0.1"
    port: int = 2942
    passphrase: str = ""            # or env SCVC_PASSPHRASE
    # push-to-talk
    ptt_key: str = "caps_lock"      # pynput key name or a single character
    ptt_joystick: int = -1          # joystick index, -1 = not used
    ptt_joystick_button: int = 0
    mic_device: str | int | None = None
    # speech to text
    stt_engine: str = "whisper"     # whisper | parakeet
    stt_model: str = "tiny.en"      # whisper model: tiny.en (fast), base.en, small.en
    stt_threads: int = 2
    parakeet_model_dir: str = ""    # folder of sherpa-onnx parakeet int8 model
    # intent
    embedder: str = "auto"          # auto | model2vec | ngram
    coverage: bool = True           # voice access to every API action and field
    threshold: float = 0.45
    strict: bool = False            # firmer match before anything acts
    intents_file: str = ""          # extra/override intents TOML
    # speech out
    tts: str = "sapi"               # sapi | piper | print | none
    piper_model: str = ""           # path to a piper .onnx voice
    tts_rate: int = 190
    ack: str = "speech"             # speech | tone | none : feedback after an action
    # callouts (spoken warnings without being asked)
    callouts: bool = False
    callout_list: list[str] = field(default_factory=lambda: [
        "shields_low", "hull_low", "fuel_low", "quantum_fuel_low",
        "oxygen_low", "quantum_arrived", "major_warning"])
    # telemetry: "auto" streams continuously only when callouts need it, otherwise
    # fetches one fresh frame per command (zero cost between commands)
    stream: str = "auto"            # auto | continuous | on_demand
    # behaviour
    dry_run: bool = False
    confirm_seconds: float = 6.0


def default_path() -> Path:
    base = os.environ.get("APPDATA") or os.path.join(Path.home(), ".config")
    return Path(base) / "scvc" / "config.toml"


def load(path: str | Path | None = None) -> Config:
    cfg = Config()
    candidates = [Path(path)] if path else [Path("config.toml"), default_path()]
    for p in candidates:
        if p.is_file():
            with open(p, "rb") as fh:
                data = tomllib.load(fh)
            known = {f.name for f in fields(Config)}
            unknown = set(data) - known
            if unknown:
                raise ValueError(f"{p}: unknown settings {sorted(unknown)}")
            for k, v in data.items():
                setattr(cfg, k, v)
            cfg._source = str(p)  # type: ignore[attr-defined]
            break
    else:
        if path:
            raise FileNotFoundError(path)
    cfg.passphrase = os.environ.get("SCVC_PASSPHRASE", cfg.passphrase)
    return cfg
