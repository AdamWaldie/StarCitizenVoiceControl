# Star Citizen telemetry protos

The `.proto` files under `sc/`, and `fields.toml` (the SDK's field catalog,
from `crates/sc-field-catalog`), are unmodified copies from the official
**Star Citizen SDK sc-5.0.4** (Star Citizen Alpha 5.0.0, schema
`sc.game.telemetry.v1`), published by Cloud Imperium Games at
<https://github.com/cig-oss/starcitizen-sdk>.

Copyright Cloud Imperium Games. They are covered by the Star Citizen
Developer Terms and Licence in `LICENSE-StarCitizen-Developer-Terms.txt`,
not by this project's own licence.

Changes: none. The files are loaded at runtime as-is. `fields.toml` gives the
names, units and display rules that readouts use, so spoken values match the
Telemetry Viewer and StarDeck.

When a new game release ships, download its SDK and replace these three files.
