import React, { useMemo } from "react";
import { Box, Text } from "@zenbu-labs/pixel";
import type { SimData } from "./data.js";
import { tempAt } from "./data.js";
import { colorFor } from "./color.js";
import { buildChart, scrubFraction } from "./chart.js";
import { describeHour } from "./state.js";

const CHART_W = 96;
const CHART_H = 10;
const TRACK_W = 96;

export function ZoneGrid({ data, hour }: { data: SimData; hour: number }) {
  const cells = [];
  for (let z = 0; z < data.zones; z++) {
    const t = tempAt(data, hour, z);
    cells.push(
      <Box
        key={z}
        style={{
          width: 30,
          height: 8,
          background: colorFor(t, data.min, data.max),
          padding: 1,
          flexDirection: "column",
        }}
      >
        <Text style={{ color: "#ffffff", fontSize: 14 }}>{`Zone ${z}`}</Text>
        <Text style={{ color: "#ffffff", fontSize: 20 }}>{`${t.toFixed(2)} C`}</Text>
      </Box>,
    );
  }
  return (
    <Box style={{ flexDirection: "row", flexWrap: "wrap", gap: 2, width: 66 }}>{cells}</Box>
  );
}

export function EndUseChart({ data, hour }: { data: SimData; hour: number }) {
  const chart = useMemo(() => buildChart(data, hour, CHART_W, CHART_H), [data, hour]);
  const rows = [];
  for (let r = CHART_H; r >= 1; r--) {
    const cells = chart.columns.map((col, i) => (
      <Box
        key={i}
        style={{
          width: 1,
          height: 1,
          background: col.rows >= r ? (col.isMarker ? "#ffffff" : "#d73027") : "#1a1a2e",
        }}
      />
    ));
    rows.push(
      <Box key={r} style={{ flexDirection: "row" }}>
        {cells}
      </Box>,
    );
  }
  return <Box style={{ flexDirection: "column" }}>{rows}</Box>;
}

export function Scrubber({ data, hour }: { data: SimData; hour: number }) {
  const filled = Math.round(scrubFraction(hour, data.hours) * TRACK_W);
  return (
    <Box style={{ flexDirection: "row" }}>
      <Box style={{ width: Math.max(0, filled), height: 1, background: "#4575b4" }} />
      <Box style={{ width: Math.max(0, TRACK_W - filled), height: 1, background: "#444444" }} />
    </Box>
  );
}

/** Presentational only: main.tsx owns the scrub/play state and re-renders. */
export function App({ data, hour, playing }: { data: SimData; hour: number; playing: boolean }) {
  return (
    <Box style={{ flexDirection: "column", padding: 1, gap: 1 }}>
      <Text style={{ fontSize: 18, color: "#ffffff" }}>
        {`Fluxion results viewer (spike #4894)  hour ${hour} of ${data.hours - 1}  (${describeHour(hour)})${playing ? "  [playing]" : ""}`}
      </Text>
      <ZoneGrid data={data} hour={hour} />
      <Text style={{ color: "#cccccc" }}>
        {"End use, heating + cooling kWh per hour (peak per column, white column is the scrub position)"}
      </Text>
      <EndUseChart data={data} hour={hour} />
      <Scrubber data={data} hour={hour} />
      <Text style={{ color: "#888888" }}>
        {"Keys: left/right 1h, shift+left/right 24h, space play/pause, q quit"}
      </Text>
    </Box>
  );
}
