import React from "react";
import { createRoot } from "@zenbu-labs/pixel";
import { loadSimData } from "./data.js";
import { App } from "./app.js";
import { initialState, scrubBy, tick, togglePlay, type ViewerState } from "./state.js";

// The pixel shell is deliberately thin: all data, color, chart, and scrub
// logic lives in pure modules (data.ts, color.ts, chart.ts, state.ts) that
// selftest.ts verifies headlessly. This file only owns the viewer state,
// wires keys and the playback timer to it, and re-renders on change.

const file = process.argv[2] ?? "fixtures/multizone-denver.json";
const data = loadSimData(file);

let state: ViewerState = initialState();
let timer: ReturnType<typeof setInterval> | null = null;

const root = createRoot({
  name: "fluxion-terminal-viewer",
  onKey: (event) => {
    if (event.kind === "release") return;
    const key = (event.key ?? "").toLowerCase();
    const step = event.mods?.shift ? 24 : 1;
    if (key === "q" || key === "escape") {
      if (timer) clearInterval(timer);
      root.stop(0);
      return;
    }
    if (key.includes("right")) state = scrubBy(state, step, data.hours);
    else if (key.includes("left")) state = scrubBy(state, -step, data.hours);
    else if (key === " " || key === "space") {
      state = togglePlay(state);
      if (timer) clearInterval(timer);
      timer = state.playing
        ? setInterval(() => {
            state = tick(state, data.hours);
            render();
          }, 100)
        : null;
    } else return;
    render();
  },
});

function render() {
  root.render(<App data={data} hour={state.hour} playing={state.playing} />);
}

render();
