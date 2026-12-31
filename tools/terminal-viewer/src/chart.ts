import type { SimData } from "./data.js";

export interface ChartColumn {
  /** Peak hourly end-use (heating + cooling, kWh) in this column's window. */
  peak: number;
  /** Bar height in character rows, 0..height. */
  rows: number;
  /** True when the currently scrubbed hour falls in this column. */
  isMarker: boolean;
}

export interface Chart {
  columns: ChartColumn[];
  maxPeak: number;
  markerColumn: number;
}

/**
 * Downsample the hourly end-use series (heating + cooling) to `width`
 * columns by peak, and locate the scrub marker. Pure geometry: the pixel
 * app renders exactly what this returns, and the headless tests verify it.
 */
export function buildChart(data: SimData, hour: number, width = 96, height = 10): Chart {
  const total: number[] = new Array(data.hours);
  let maxPeak = 0;
  for (let h = 0; h < data.hours; h++) {
    total[h] = (data.heating[h] ?? 0) + (data.cooling[h] ?? 0);
  }
  const per = data.hours / width;
  const columns: ChartColumn[] = [];
  for (let c = 0; c < width; c++) {
    const start = Math.floor(c * per);
    const end = Math.min(data.hours, Math.floor((c + 1) * per));
    let peak = 0;
    for (let h = start; h < end; h++) if (total[h] > peak) peak = total[h];
    if (peak > maxPeak) maxPeak = peak;
    columns.push({ peak, rows: 0, isMarker: false });
  }
  for (const col of columns) {
    col.rows = maxPeak > 0 ? Math.max(0, Math.round((col.peak / maxPeak) * height)) : 0;
  }
  const markerColumn = Math.min(width - 1, Math.floor(hour / per));
  columns[markerColumn].isMarker = true;
  return { columns, maxPeak, markerColumn };
}

/** Fraction of the scrubber track that is filled at `hour`, 0..1. */
export function scrubFraction(hour: number, hours: number): number {
  return hours <= 1 ? 0 : hour / (hours - 1);
}
