export interface ViewerState {
  hour: number;
  playing: boolean;
}

export function initialState(): ViewerState {
  return { hour: 0, playing: false };
}

function clampHour(hour: number, hours: number): number {
  return Math.max(0, Math.min(hours - 1, Math.floor(hour)));
}

/** Pure scrub transitions, shared by the pixel app and the headless tests. */
export function scrubTo(state: ViewerState, hour: number, hours: number): ViewerState {
  return { ...state, hour: clampHour(hour, hours) };
}

export function scrubBy(state: ViewerState, delta: number, hours: number): ViewerState {
  return scrubTo(state, state.hour + delta, hours);
}

/** One playback tick: advance a day per tick so a year plays in about 365 ticks. */
export function tick(state: ViewerState, hours: number): ViewerState {
  if (!state.playing) return state;
  const next = state.hour + 24;
  if (next >= hours) return { ...state, hour: 0 };
  return { ...state, hour: next };
}

export function togglePlay(state: ViewerState): ViewerState {
  return { ...state, playing: !state.playing };
}

export function describeHour(hour: number): string {
  const day = Math.floor(hour / 24) + 1;
  const hod = hour % 24;
  return `day ${day}, ${String(hod).padStart(2, "0")}:00`;
}
