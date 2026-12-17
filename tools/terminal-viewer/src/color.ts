/**
 * Data-driven temperature color scale. The fixture run is tightly
 * controlled (about 19.6 to 24.5 C), so a fixed comfort band would paint
 * every zone the same color. The scale is anchored on the data's own
 * min and max instead.
 */

const STOPS: Array<[number, [number, number, number]]> = [
  [0.0, [49, 54, 149]], // deep blue
  [0.35, [44, 141, 176]], // teal
  [0.55, [66, 171, 93]], // green
  [0.75, [254, 204, 92]], // yellow
  [1.0, [215, 48, 39]], // red
];

export function normalize(value: number, min: number, max: number): number {
  if (max <= min) return 0.5;
  const t = (value - min) / (max - min);
  return Math.max(0, Math.min(1, t));
}

export function colorFor(value: number, min: number, max: number): string {
  const t = normalize(value, min, max);
  for (let i = 1; i < STOPS.length; i++) {
    if (t <= STOPS[i][0]) {
      const [t1, c1] = STOPS[i - 1];
      const [t2, c2] = STOPS[i];
      const f = (t - t1) / (t2 - t1);
      const r = Math.round(c1[0] + (c2[0] - c1[0]) * f);
      const g = Math.round(c1[1] + (c2[1] - c1[1]) * f);
      const b = Math.round(c1[2] + (c2[2] - c1[2]) * f);
      return `rgb(${r},${g},${b})`;
    }
  }
  const [, c] = STOPS[STOPS.length - 1];
  return `rgb(${c[0]},${c[1]},${c[2]})`;
}
