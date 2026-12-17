# Phase 0 Report: Terminal Results Viewer on pixelgui (Issue #4894)

> Phase 0 spike report for the pixelgui terminal results viewer.
> A standalone TypeScript prototype reads a real 4-zone CLI run output
> and renders zone temperatures, an end-use chart, and a year scrubber.
> Verdict: No-go on adopting pixelgui as the viewer surface now.
> The viewer core works and is renderer-agnostic; the pixel rendering
> path could not be verified in this environment and carries friction.
> Detail, measurements, and the fallback judgment follow below.

## What was built

`tools/terminal-viewer/` on this spike branch: a standalone TypeScript
process built on `@zenbu-labs/pixel` pinned to exactly 0.4.31. It reads
an existing SimulationOutput JSON (no changes to the Rust engine, the
CLI, or the output schema) and draws:

- One block per zone, colored by zone temperature at the scrubbed hour,
  on a data-driven color scale anchored on the run's own min and max.
- A time series chart of hourly end use (heating + cooling kWh), peak
  per column across 96 columns, with the scrub position marked.
- A scrubber across all 8,760 hours (arrows 1 h, shift+arrows 24 h,
  space to play or pause at one day per tick, q to quit). Zone colors,
  the chart marker, and the scrubber track update from one state, so
  they cannot drift apart.

The shell (`src/main.tsx`, `src/app.tsx`) is deliberately thin. All
data loading, orientation detection, color mapping, chart geometry,
and scrub state live in pure modules (`src/data.ts`, `src/color.ts`,
`src/chart.ts`, `src/state.ts`) that run and are tested headlessly.

## Test data

`tools/terminal-viewer/fixtures/multizone-denver.json` is a genuine
4-zone CLI run output, produced for this spike by running the existing
CLI on a 4-zone model derived from `examples/minimal.flux` with Denver
TMY weather: heating 37,301.8 kWh, cooling 3,092.3 kWh, EUI 177.17,
effective solver 5r1c, about 1 MB of JSON. Zone temperatures span
19.5529 to 24.5423 C, which is why the color scale is data-driven: a
fixed comfort band would paint every zone the same color.

## Schema finding: temperature matrix orientation

`hourly_zone_temperatures` is documented in `src/api/schema.rs` as
zone-major `[num_zones][8760]`. The CLI writer actually writes it
timestep-major `[8760][num_zones]`. Verified against the real run
output: outer length 8760, inner length 4. The loader detects the
orientation from the shape and normalizes to timestep-major, and the
self-test proves the transpose path lossless on a synthetic zone-major
copy. Any consumer of this JSON has to do the same; trusting the doc
comment produces a silently transposed temperature field. This
discrepancy is on develop today and is independent of this spike.

## Verification performed

`npm test` (src/selftest.ts), 21 checks, all passing:

- Fixture loads as 8,760 hours by 4 zones; orientation detected as
  timestep-major; data range matches the known run.
- A raw cell round-trips exactly: `hourly_zone_temperatures[4000][2]`
  is 21.61733917507692 both in the raw JSON and through the loader.
- Color spot checks: the data min maps to the cold stop
  rgb(49,54,149), the data max to the hot stop rgb(215,48,39), and
  five sampled (hour, zone) pairs produce well-formed colors at the
  right normalized positions (for example hour 6000, zone 3: 23.139 C,
  t = 0.719, rgb(225,199,92)).
- Scrub state: scrubTo, scrubBy, clamping at both ends of the year,
  playback wrap past hour 8,759, and scrub-fraction endpoints.
- Chart geometry at hours 0, 2190, 4380, 6570, and 8759: the marker
  column matches the expected column (0, 24, 48, 72, 95 of 96), exactly
  one column is marked, and all bar heights stay within the chart.

## Measurements

Machine: Linux x86_64 VM, AMD EPYC 9D25, 4 vCPUs visible, 8 GB RAM,
Node v24.22.1. Terminal: none (see the next section).

- Load and parse of the 1 MB fixture, including the full min and max
  scan: 15.6 ms.
- Scrub compute: a full-year sweep of 8,760 scrub updates, each doing
  the exact computation a re-render needs (four zone colors plus the
  full 96-column chart geometry), took 292.3 ms, a mean of 0.033 ms
  per update. Compute is not the bottleneck; nothing in the data path
  stands between the user and a responsive scrubber.
- Memory: RSS 93.4 MB after load in the Node test process, 101.3 MB
  after the sweep. That is the Node runtime plus the parsed data; the
  pixel engine's own footprint was not measurable here (next section).

## What could not be verified, stated plainly

The actual Kitty-protocol rasterization was not verified. This VM has
no Kitty-protocol terminal, runs as root, and cannot load AppArmor
profiles. Concretely, with the bundled app launched through the pixel
launcher as a non-root user under Xvfb with a pty:

- The launcher booted the patched Electron engine and began the
  terminal handshake (it emitted its Kitty graphics capability query).
- The engine then exited without rendering a frame, because the pty
  does not answer its capability queries the way a real Kitty, Ghostty,
  or WezTerm terminal does, and the Chromium sandbox setup it wants
  (an AppArmor profile granting unprivileged user namespaces, or a
  setuid chrome-sandbox helper) is only partially available here.
- The pixel launcher also refuses to run as root at all, which is a
  real constraint for container and CI use.

So: startup time to first frame, rendered frame latency while
scrubbing, the engine's memory, and the visual quality of the zone
blocks are all unmeasured. The vendor's 120 fps headline was not
relied on and is not confirmed or refuted by this spike. On a real
Ghostty or WezTerm workstation the engine would very likely render
(it is the same stack terminal-browser ships on), but Phase 0 does not
grade on very likely.

## What the install actually does, on the record

Installing `@zenbu-labs/pixel` runs a postinstall that downloads a
patched Electron v45.5.0 build (about 272 MB extracted) from Zenbu
Labs' GitHub releases (primary mirror
`github.com/zenbu-labs/terminal-browser/releases/download/electron-v45.5.0`),
checks a SHA-256 marker file in the extracted runtime, and the app
must be launched through the package's own launcher, which waits for
Electron readiness before loading the entry. An execution-risk check
flagged the package content during this spike. Alex was told in plain
words that continuing meant importing and running that code, and
approved it twice in chat on 2026-12-16 ("OK to run the pixel install
and viewer in the isolated worktree", then, after the specific flag
was put to him, "Run the pixel code anyway in the isolated worktree").
The work ran only in the isolated worktree for this spike.

## Scoring against the pre-registered bars

1. Loads a real multi-zone run output without preprocessing: PASS.
   The fixture loads directly; orientation detection replaces any
   converter step.
2. Scrubbing stays responsive, measured: PARTIAL. Compute per update
   is 0.033 ms, but rendered frame latency is unmeasured because the
   rendering path could not run in this environment.
3. Zone colors match the underlying hourly values on spot checks:
   PASS (checks and numbers in the verification section).
4. Startup time and memory stated plainly: PARTIAL. Load time and
   Node-process memory are measured above; engine startup and memory
   are not.

The Go bar requires all four to hold. Two are partial, both because
the pixel rendering path is unverifiable in this environment and
carries setup friction (non-root requirement, AppArmor profile,
272 MB patched Electron download) that a results viewer should not
impose on a developer who just ran a simulation.

## Fallback judgment, honestly

The same viewer on a local web page would have been just as good for
the actual job (checking a run), and better on every operational axis:
it runs anywhere, its rendering is verifiable in CI with a headless
browser, and it needs no patched runtime. Plain Kitty image display
plus a text TUI covers the static half of the job (one rendered frame
per hour) with no new dependency at all, at the cost of the
synchronized scrub interaction. What pixelgui uniquely offers, a
pixel-perfect interactive GUI inside the terminal, is real but is a
preference about where the pixels live, not a capability the results
story needs.

## Verdict

No-go on adopting pixelgui for the Fluxion results viewer. Narrower
rescope, if the in-terminal need persists: keep this spike's viewer
core (it is renderer-agnostic and fully tested) and put the same three
views on a local web page served next to the CLI output, or revisit
pixelgui after it reaches a stable 1.0 with working docs and a
verifiable headless mode. The prototype stays on this spike branch as
the reference implementation either way.

This is a developer power-user surface only. Nothing in this spike
changes the primary results path, and Kitty-protocol terminals would
remain a minority of Fluxion users even if the verdict had been Go.
