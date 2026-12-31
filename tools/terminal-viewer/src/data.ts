import { readFileSync } from "node:fs";

export interface SimData {
  hours: number;
  zones: number;
  /** temps[hour][zone], normalized to timestep-major regardless of file layout. */
  temps: number[][];
  orientation: "timestep-major" | "zone-major";
  heating: number[];
  cooling: number[];
  min: number;
  max: number;
  eui?: number;
  heatingEnergy?: number;
  coolingEnergy?: number;
  solver?: string;
}

const EXPECTED_HOURS = 8760;

/**
 * Detect the layout of hourly_zone_temperatures.
 *
 * The schema doc in src/api/schema.rs describes the field as zone-major
 * [num_zones][8760], but the CLI writer emits timestep-major
 * [8760][num_zones] (verified against a real CLI run, fixture
 * multizone-denver.json: outer length 8760, inner length 4). Never trust
 * the doc comment; decide from the shape.
 */
export function detectOrientation(raw: number[][]): "timestep-major" | "zone-major" {
  const outer = raw.length;
  const inner = raw[0]?.length ?? 0;
  if (outer === EXPECTED_HOURS && inner !== EXPECTED_HOURS) return "timestep-major";
  if (inner === EXPECTED_HOURS && outer !== EXPECTED_HOURS) return "zone-major";
  if (outer === EXPECTED_HOURS && inner === EXPECTED_HOURS) {
    throw new Error("ambiguous square temperature matrix, cannot detect orientation");
  }
  throw new Error(`unexpected temperature matrix shape ${outer}x${inner}`);
}

export function normalizeTemps(raw: number[][]): { temps: number[][]; orientation: SimData["orientation"] } {
  const orientation = detectOrientation(raw);
  if (orientation === "timestep-major") return { temps: raw, orientation };
  const hours = raw[0].length;
  const zones = raw.length;
  const temps: number[][] = new Array(hours);
  for (let h = 0; h < hours; h++) {
    const row = new Array(zones);
    for (let z = 0; z < zones; z++) row[z] = raw[z][h];
    temps[h] = row;
  }
  return { temps, orientation };
}

export function loadSimData(path: string): SimData {
  const parsed = JSON.parse(readFileSync(path, "utf8"));
  const raw = parsed.hourly_zone_temperatures;
  if (!Array.isArray(raw) || raw.length === 0) {
    throw new Error("hourly_zone_temperatures missing or empty");
  }
  const { temps, orientation } = normalizeTemps(raw);
  let min = Infinity;
  let max = -Infinity;
  for (const row of temps) {
    for (const v of row) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  const series = (key: string): number[] =>
    Array.isArray(parsed[key]) && parsed[key].length === temps.length ? parsed[key] : [];
  return {
    hours: temps.length,
    zones: temps[0].length,
    temps,
    orientation,
    heating: series("hourly_heating_kwh"),
    cooling: series("hourly_cooling_kwh"),
    min,
    max,
    eui: parsed.eui,
    heatingEnergy: parsed.heating_energy,
    coolingEnergy: parsed.cooling_energy,
    solver: parsed.effective_solver,
  };
}

export function tempAt(data: SimData, hour: number, zone: number): number {
  const h = Math.max(0, Math.min(data.hours - 1, Math.floor(hour)));
  return data.temps[h][zone];
}
