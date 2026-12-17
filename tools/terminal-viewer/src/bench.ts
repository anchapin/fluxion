import { performance } from "node:perf_hooks";
import { loadSimData, tempAt } from "./data.js";
import { colorFor } from "./color.js";
import { buildChart } from "./chart.js";

// Measurements for the Phase 0 report. The scrub sweep performs, for every
// one of the 8,760 hours, exactly the computation a re-render needs: the
// four zone colors plus the full chart geometry. That is the honest
// headless proxy for scrub latency; the pixel rasterization itself needs
// a real Kitty-protocol terminal and is measured separately (render
// smoke) or called out as unverified in the report.

const fixture = process.argv[2] ?? "fixtures/multizone-denver.json";

const t0 = performance.now();
const data = loadSimData(fixture);
const t1 = performance.now();
console.log(`load+parse: ${(t1 - t0).toFixed(1)} ms (${data.hours} hours x ${data.zones} zones)`);

const rssAfterLoad = process.memoryUsage().rss;

// Warm-up pass, then a timed full-year scrub sweep.
function scrubStep(hour: number): number {
  let acc = 0;
  for (let z = 0; z < data.zones; z++) acc += colorFor(tempAt(data, hour, z), data.min, data.max).length;
  const chart = buildChart(data, hour, 96, 10);
  return acc + chart.markerColumn;
}
let sink = 0;
for (let h = 0; h < data.hours; h++) sink += scrubStep(h);
const t2 = performance.now();
for (let h = 0; h < data.hours; h++) sink += scrubStep(h);
const t3 = performance.now();
const sweepMs = t3 - t2;
console.log(
  `scrub sweep: ${data.hours} updates in ${sweepMs.toFixed(1)} ms, mean ${(sweepMs / data.hours).toFixed(3)} ms per update (compute only)`,
);
console.log(`rss after load: ${(rssAfterLoad / 1048576).toFixed(1)} MB, rss after sweep: ${(process.memoryUsage().rss / 1048576).toFixed(1)} MB`);
console.log(`sink (kept to prevent dead-code elimination): ${sink}`);
