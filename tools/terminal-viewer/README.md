# Fluxion terminal viewer (spike, issue #4894)

Phase 0 prototype: an interactive terminal viewer for Fluxion
`SimulationOutput` JSON, built on `@zenbu-labs/pixel` 0.4.31 (pinned).
It is a standalone process that reads a results file; it does not touch
the Rust engine, the CLI, or the output schema.

## What it shows

- One block per zone, colored by that zone's temperature at the scrubbed
  hour, on a data-driven color scale (anchored on the run's own min and
  max, because real runs are tightly controlled and a fixed comfort band
  would paint every zone the same color).
- A time series chart of hourly end use (heating + cooling kWh), peak
  per column, with the scrub position marked.
- A scrubber across all 8,760 hours: arrow keys move 1 hour,
  shift+arrows move 24 hours, space plays or pauses (one day per tick),
  q quits. Zone colors, the chart marker, and the scrubber track all
  update together from one state.

## Run it

Needs a Kitty-protocol terminal (Ghostty, WezTerm, or Kitty) on Linux
or macOS, and a non-root user on Linux (the pixel launcher refuses to
run its Chromium sandbox as root).

```bash
npm install
npm start fixtures/multizone-denver.json   # or: pixel build/main.cjs <file>
```

`fixtures/multizone-denver.json` is a genuine 4-zone CLI run output
(Denver TMY weather, heating 37,301.8 kWh, cooling 3,092.3 kWh, EUI
177.17, solver 5r1c), kept as the test fixture.

## Layout note

`hourly_zone_temperatures` is documented in the Rust schema as
zone-major `[zones][8760]`, but the CLI writes it timestep-major
`[8760][zones]`. The loader detects the orientation from the shape and
normalizes; never trust the doc comment. See `src/data.ts`.

## Verify without a terminal

The viewer core (data loading, orientation detection, color scale,
chart geometry, scrub state) is pure TypeScript and is checked
headlessly:

```bash
npm test    # selftest: loading, orientation, color spot checks, scrub, chart
npm run bench   # load time, scrub-update compute latency, memory
```

What this does not verify: the actual Kitty rasterization. That needs a
real Kitty-protocol terminal; see the Phase 0 report
(`docs/spikes/4894-phase0-report.md`) for what was and was not verified
in the build environment.
