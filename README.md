# StarCitizenVoiceControl

Local, lightweight voice control and spoken readouts for Star Citizen, built on
the game's official **Telemetry API** (Star Citizen Alpha 5.0, SDK sc-5.0.4).

Hold a key, speak naturally, let go:

> "Could you put the landing gear down" → gear deploys, *"Gear down"*
> "Are my shields holding?" → *"Shields at 81 percent. Weak: back 40."*
> "Kill the lights" (already off) → *"Already off."*  — nothing is sent
> "Eject" → *"Confirm eject?"* → "Confirm" → ejects

> **Unofficial.** This is an independent community project. It is not endorsed
> or supported by Cloud Imperium Games or Roberts Space Industries.

## How it works

```
 hold key ─► mic (only while held) ─► Whisper (local) ─► text
                                                          │
   intent engine: nearest meaning among ~1,070 example phrases covering
   every game action and telemetry field, + on/off + live ship state
                                                          │
            ┌─────────────────────────────────────────────┴───┐
            ▼                                                 ▼
  TriggerGameAction (at most one)                spoken readout from telemetry
            └────────────► spoken reply (Windows voice / Piper) ◄┘
```

- **Intent, not keywords.** Every phrase in [`scvc/intents.toml`](scvc/intents.toml)
  is embedded once with [model2vec](https://github.com/MinishLab/model2vec)
  `potion-base-8M`, a static embedding model (a lookup table, no neural network at
  run time, numpy only, 30 MB). What you say goes to the closest meaning, so
  "we need a pad to land" finds *request landing* without that phrase being
  listed. On/off is decided separately, and the live telemetry is used to turn
  "landing gear" into the right direction and to skip commands that would do
  nothing.
- **Everything the API offers is reachable.** On top of ~80 hand-written intents,
  the service generates the rest from two official sources: the SDK's **field
  catalog** (one readout for each of its 124 voice-usable telemetry fields, and an
  on/off control for each field an action mirrors, such as cruise control, IFCS core
  or the weapon pip settings) and the game's **live action list** (every remaining
  action, phrased from its name; `x_on/x_off/x_toggle` families become one
  control). 190 of the 191 actions in the current build are reachable; the
  exception, `v_self_destruct`, is blocked on purpose. When a game patch adds actions, they
  get voice commands the next time the service connects. Hand-written intents win
  any near tie.
- **Speech to text** is [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
  `tiny.en`, int8 on 2 CPU threads, primed with ship vocabulary
  (VTOL, SCM, mobiGlas, IFCS…). It runs once, after you release the key.
  [Parakeet](https://k2-fsa.github.io/sherpa/onnx/) is an option (see below).
- **Telemetry** uses the official CIG `.proto` files, compiled in memory at start.
  By default the service fetches **one frame per command** instead of holding a
  20 Hz stream open, so it costs nothing between commands.

### Measured cost

Measured on a 4-core cloud VM against a mock game streaming at 20 Hz:

| | |
|---|---|
| Idle CPU (default, on-demand telemetry) | **0.07 % of one core** |
| Idle CPU with callouts on (continuous stream) | 1.3 % of one core |
| Intent matching (287 intents) | 0.75 ms per command |
| Telemetry fetch + action | 10–65 ms |
| Speech to text, `tiny.en`, 2 threads | ~0.3 s per command |
| Memory | ~200 MB before Whisper, plus ~75 MB for `tiny.en` |

### Why these speech-to-text defaults

Five local engines, 16 synthesized commands with background noise added, scored on
whether the final action or readout was right (2 CPU threads):

| Engine | Median latency | Correct | Notes |
|---|---|---|---|
| **Whisper tiny.en** + ship-vocabulary prompt | **286 ms** | **16/16** | default, 75 MB |
| Whisper base.en + prompt | 661 ms | 14/16 | heard "NAV" as "an AV" |
| Moonshine tiny | 117 ms | 12/16 | can't be primed: "veto" for VTOL, "citrippe" for sitrep |
| Moonshine base | 154 ms | 12/16 | same jargon misses |
| Parakeet TDT 0.6B int8 | 211 ms | 16/16 | 630 MB model, much more RAM |

Ship jargon decides it: an engine that can't be primed with vocabulary mishears
VTOL, SCM and sitrep. Set `stt_engine = "parakeet"` if you have RAM to spare and
want it a little faster. These are synthetic voices; tell us how your own voice fares.

A desktop CPU will be faster than this VM. Between commands nothing runs: the
microphone is closed and Whisper is idle.

## Install (Windows)

1. Install **Python 3.11 or newer** from python.org (tick *Add to PATH*).
2. In this folder:

   ```bash
   python -m venv .venv
   ```

   ```bash
   .venv\Scripts\pip install -r requirements.txt
   ```

   On the first run it downloads the Whisper model (~75 MB) and the intent
   model (~30 MB) from Hugging Face; after that it works offline.
3. **In the game:** *Options → Comms, FOIP, VR & Head Tracking*:
   - **Game Telemetry**: Yes
   - **Game Telemetry Actions**: Yes (needed for commands; readouts work without it)
   - **Local Services Access**: Local Only
   - copy **Game Telemetry Passphrase**
4. Copy `config.example.toml` to `config.toml` and paste the passphrase into it
   (or set the `SCVC_PASSPHRASE` environment variable). Pick a push-to-talk key
   the game doesn't use: the default is **Scroll Lock**. For a HOTAS button, set
   `ptt_joystick` and install `pygame-ce`.
5. Run `start.bat` (or `.venv\Scripts\python -m scvc`).

### Try it without the game

```bash
python -m scvc --mock --text
```

`--mock` starts a fake game with a simulated ship; `--text` lets you type
instead of speak. Other options: `--dry-run` (never sends actions),
`--list-actions` (shows what the game offers and which actions have voice
intents), `-v` (shows how each phrase was matched).

## What you can say

Everything the game's Telemetry API offers. Phrasing is free; these are examples
of the hand-written intents, and `--list-actions` shows every action with whether
it is hand-written (`voice`) or generated (`auto`).

| Area | Examples |
|---|---|
| Flight | gear up/down, VTOL, decoupled/coupled, speed limiter on/off/up/down, G-safe, ESP, gravity compensation, proximity assist, stability, wind compensation, advanced HUD, flight ready |
| Modes | NAV / SCM, flight / guns / scan / quantum / mining / salvage / refuel mode, engage quantum |
| Power | ship power, shields, weapons, engines on/off |
| Ship | lights, night vision, open/close/lock doors, lock ports, gimbals locked/free, staggered fire |
| Comms & sensors | request landing, loading area, docking, ping, charged ping, scan, hail target |
| Personal | mobiGlas, starmap, flashlight, helmet, visor wipe, recenter view, wave/salute/dance |
| Needs "confirm" | eject, emergency exit, jettison volatile cargo |
| Readouts | status/sitrep, fuel, quantum fuel, shields, hull, speed, altitude, heading, quantum ETA, location, credits, CrimeStat, vitals, oxygen, mission, countermeasures, weapons, power, flight assists, boost, warnings, performance |
| Meta | confirm, cancel, say again, what can you do |

Ask about any device ("is my gear down?", "are the doors locked?"), or just say
its name ("landing gear"), to hear its state. Changing it needs a direction or
"toggle": "gear down", "toggle the lights".

Beyond these, every catalog field answers by name: "what's my heart rate",
"radar altitude", "how's my front shield", "quantum spool", "packet loss",
"have I landed", "what star system are we in"… And every other game action works
by saying what it does: "focus the salvage beam left", "increase the tractor beam
distance", "use mining consumable one", "take a bow", "turn on cruise control".
If you ask to change something the API can only read, it tells you so.

A few rules keep it safe and predictable:

- A question never fires an action. "Is the quantum drive ready?" answers; it
  does not engage. "Can you lower the gear" counts as a command.
- "toggle" or "flip" always toggles, whatever else is said.
- Actions need a slightly firmer match than readouts, so stray chatter on the
  push-to-talk key ("that was close") is met with "Say again?" instead of shutting doors.
- A sentence that mentions a command only in passing ("dude, eject is broken on that
  ship") gets "Say again?". The cues are several words the match doesn't explain, or
  talk to or about people ("you", "he", "dude").
- Common speech-to-text spellings are fixed before matching ("v toll", "mobi glass",
  "gimbles", "q t fuel", "third" → 3).

### Add your own phrasings

Edit `scvc/intents.toml`, or put extra intents in your own file and set
`intents_file` in `config.toml`. A few varied examples per intent are enough. Run
with `-v` to see the match score of each command; if it acts on things you
didn't mean, raise `threshold`.

## Callouts (off by default)

Set `callouts = true` to have it speak, without being asked, when shields, hull,
hydrogen, quantum fuel or oxygen run low, when quantum travel ends, and when a
major warning light comes on. Callouts only speak. They can never trigger an
action.

## Rules this follows

The [Star Citizen Developer Terms](scvc/proto/LICENSE-StarCitizen-Developer-Terms.txt)
allow free, non-commercial tools on the Telemetry API, with conditions this
project is built around:

- **Every action is player-initiated.** One spoken command sends at most one
  game action, only after you hold the talk key and speak. There are no macros,
  and telemetry never triggers an action (callouts only speak).
- **No combat automation.** The game only offers non-combat actions; this
  project additionally refuses `v_self_destruct` and asks for confirmation
  before eject, emergency exit and cargo jettison.
- The game rate-limits actions; this tool sends one per command.

## Data and privacy

- Your voice is recorded only while the talk key is held, transcribed on your PC,
  and discarded. Nothing is saved.
- Telemetry is read from `127.0.0.1` and stays on your PC. Nothing is sent
  anywhere else.
- Network use: a one-time download of the speech and intent models from Hugging
  Face on first run.
- The passphrase is stored in plain text in your `config.toml` (git-ignored).
  Keep that file private. If it leaks, make a new one in the game.

## Limitations

- The Telemetry API is new and CIG says it may change between game releases.
  When a new SDK ships, replace the two files in `scvc/proto/sc/game/telemetry/v1/`.
- Some actions answer `MAP_INACTIVE` outside the right ship or seat (mining,
  salvage, turrets). The service says "Not available right now."
- Push-to-talk keys are not swallowed: the game also sees the key press.
- English only (`*.en` Whisper models). A multilingual model (`base`) can be set in
  `stt_model`, but the example phrases are English.

## Support

Report problems and questions through this repository's GitHub issues.

## Development

```bash
pip install -r requirements.txt pytest
```

```bash
python -m pytest
```

The tests cover intent matching on paraphrases (not copies of the examples),
on/off and state logic, readouts, callouts, and full gRPC round trips against the
bundled mock game (`python -m scvc.mock_server`).

### Measuring phrasing

`tests/data/eval_set.json` has 1,266 spoken phrasings, written separately from the
intent examples by three writers who saw only the list of commands and readouts,
never the code. 130 of them are chatter that must get no response. `dev`, `test`
and `fresh` have all been tuned on by now. `fresh2` has not, and is the honest
figure for wording nobody has tuned against:

```bash
python -m scvc.evaluate tests/data/eval_set.json --split fresh2 --show
```

| | dev | test | fresh | fresh2 (untuned) |
|---|---|---|---|---|
| Original code | 87.7% | 79.6% | 75.0% | 73.8% |
| Now | 100% | 100% | 100% | 88.9% |
| Chatter that got a response | 1/25 → 0 | 4/25 → 0 | 22/40 → 0 | 24/40 → 12/40 |

On new wording, about 9 commands in 10 are understood. Most of the rest get
"Say again?" rather than a wrong action. Chatter is the weak spot: in `fresh2`, 12
of 40 chatter lines got a response, and 5 of those set off an action (open doors,
dance, two ATC requests, salvage mode). Push-to-talk is the main protection, so
keep crew talk on your normal voice-chat key.

If chatter still gets through, set `strict = true` in `config.toml`. Actions then
need a clearer match and fewer off-topic words, and emotes lose their leniency.
Readouts are unaffected. On `fresh2`, strict mode cuts chatter that sets off an
action from 5 of 40 to 1, while real commands get "Say again?" 27 times in 284
instead of 13 (accuracy 87.3% instead of 88.9%). Score it with `--strict`.
These two settings were picked by trying a few on all four splits, `fresh2` included.
`tests/test_eval.py` fails if any split drops noticeably.

## Licences

This project's own code has no licence file yet; the repository owner chooses one.
The files in `scvc/proto/` are unmodified copies from the official Star Citizen
SDK, © Cloud Imperium Games, under the Star Citizen Developer Terms and Licence;
see [`scvc/proto/NOTICE.md`](scvc/proto/NOTICE.md).
`scvc/data/known_actions.toml` lists the actions the game advertised in PTU
5.0.205, as published by the community project
[zolij/verse-data-gateway](https://github.com/zolij/verse-data-gateway)
(Apache-2.0). It is only used until the live game answers.
