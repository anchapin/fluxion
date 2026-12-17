import { readFileSync } from "node:fs";
import { loadSimData, normalizeTemps, tempAt } from "./data.js";
import { colorFor, normalize } from "./color.js";
import { buildChart, scrubFraction } from "./chart.js";
import { initialState, scrubBy, scrubTo, tick, togglePlay } from "./state.js";

// Headless verification for the viewer core. Everything the pixel shell
// draws is computed by these pure modules, so checking them checks what
// the user would see, short of the terminal rasterization itself (which
// needs a real Kitty-protocol terminal and is called out in the report).

let failures = 0;
function check(name: string, ok: boolean, detail = "") {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${detail ? `  (${detail})` : ""}`);
  if (!ok) failures++;
}

const fixture = process.argv[2] ?? "fixtures/multizone-denver.json";
const data = loadSimData(fixture);

// 1. Loading and orientation detection on the real fixture.
check("fixture loads", data.hours === 8760 && data.zones === 4, `${data.hours} hours, ${data.zones} zones`);
check("orientation detected as timestep-major", data.orientation === "timestep-major");
check(
  "data range matches known run",
  Math.abs(data.min - 19.5529) < 0.01 && Math.abs(data.max - 24.5423) < 0.01,
  `min ${data.min.toFixed(4)}, max ${data.max.toFixed(4)}`,
);

// Independent cross-check of one raw cell against the raw JSON on disk.
const raw = JSON.parse(readFileSync(fixture, "utf8"));
const rawCell = raw.hourly_zone_temperatures[4000][2];
check(
  "raw cell [4000][2] round-trips through the loader",
  tempAt(data, 4000, 2) === rawCell,
  `loader ${tempAt(data, 4000, 2)}, raw ${rawCell}`,
);

// 2. Orientation detection on a synthetic zone-major matrix (transpose).
const zoneMajor: number[][] = [];
for (let z = 0; z < data.zones; z++) {
  const row = new Array(data.hours);
  for (let h = 0; h < data.hours; h++) row[h] = data.temps[h][z];
  zoneMajor.push(row);
}
const flipped = normalizeTemps(zoneMajor);
check("zone-major input detected", flipped.orientation === "zone-major");
check(
  "zone-major transpose is lossless",
  flipped.temps[1234][3] === data.temps[1234][3] && flipped.temps[8759][0] === data.temps[8759][0],
);

// 3. Color spot checks: recomputed independently from the scale stops.
//    min maps to the first stop, max to the last stop, mid by interpolation.
check("color at data min is the cold stop", colorFor(data.min, data.min, data.max) === "rgb(49,54,149)", colorFor(data.min, data.min, data.max));
check("color at data max is the hot stop", colorFor(data.max, data.min, data.max) === "rgb(215,48,39)", colorFor(data.max, data.min, data.max));
const samples: Array<[number, number]> = [
  [0, 0],
  [1000, 1],
  [4000, 2],
  [6000, 3],
  [8759, 0],
];
let monotone = true;
for (const [h, z] of samples) {
  const v = tempAt(data, h, z);
  const t = normalize(v, data.min, data.max);
  const c = colorFor(v, data.min, data.max);
  console.log(`  sample hour ${h} zone ${z}: ${v.toFixed(3)} C, t=${t.toFixed(3)}, color ${c}`);
  if (t < 0 || t > 1 || !/^rgb\(\d+,\d+,\d+\)$/.test(c)) monotone = false;
}
check("sampled zone colors are well formed and in range", monotone);
// Ordering: a warmer sample must not normalize below a colder one.
const cold = Math.min(...samples.map(([h, z]) => tempAt(data, h, z)));
const warm = Math.max(...samples.map(([h, z]) => tempAt(data, h, z)));
check("color scale is monotone in temperature", normalize(cold, data.min, data.max) <= normalize(warm, data.min, data.max));

// 4. Scrub state transitions at sampled hours.
let s = initialState();
s = scrubTo(s, 5000, data.hours);
check("scrubTo lands on the requested hour", s.hour === 5000);
s = scrubBy(s, 24, data.hours);
check("scrubBy +24 advances a day", s.hour === 5024);
s = scrubBy(s, -100000, data.hours);
check("scrub clamps at hour 0", s.hour === 0);
s = scrubTo(s, 999999, data.hours);
check("scrub clamps at the last hour", s.hour === data.hours - 1);
s = togglePlay(scrubTo(initialState(), 8750, data.hours));
const afterTick = tick(s, data.hours);
check("playback tick wraps to 0 past the end of the year", afterTick.hour === 0, `8750 + 24 -> ${afterTick.hour}`);
check("scrub fraction endpoints", scrubFraction(0, data.hours) === 0 && scrubFraction(data.hours - 1, data.hours) === 1);

// 5. Chart geometry: marker column tracks the scrub hour, bars are bounded.
for (const hour of [0, 2190, 4380, 6570, 8759]) {
  const chart = buildChart(data, hour, 96, 10);
  const expected = Math.min(95, Math.floor(hour / (data.hours / 96)));
  const ok =
    chart.markerColumn === expected &&
    chart.columns[expected].isMarker &&
    chart.columns.every((c) => c.rows >= 0 && c.rows <= 10) &&
    chart.columns.filter((c) => c.isMarker).length === 1;
  check(`chart marker and bounds at hour ${hour}`, ok, `marker column ${chart.markerColumn}, max peak ${chart.maxPeak.toFixed(2)} kWh`);
}

console.log(failures === 0 ? "\nALL CHECKS PASSED" : `\n${failures} CHECK(S) FAILED`);
process.exit(failures === 0 ? 0 : 1);
