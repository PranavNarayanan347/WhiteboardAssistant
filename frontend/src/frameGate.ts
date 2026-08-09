/**
 * The client-side change-detection gate (spec §3.2) — the cheapest and most
 * important cost lever in the system. Frames only leave the browser when the
 * board has *meaningfully changed* and then *stopped changing*.
 *
 * Deliberately pure: it takes 64x48 grayscale thumbnails and a clock, so it is
 * fully unit-testable without a camera.
 */

export const THUMB_W = 64;
export const THUMB_H = 48;

export interface GateConfig {
  /** Mean abs diff (0-255) between consecutive ticks, above which the board is moving. */
  motionThreshold: number;
  /** Mean abs diff vs the last *sent* frame required to count as a real change. */
  changeThreshold: number;
  /** How long motion must stay below `motionThreshold` before the board counts as settled. */
  settleMs: number;
}

/**
 * Starting points, not truths — §9 says resolve these on a real board, which is
 * why the UI exposes all three as live controls.
 *
 * Measured through the real capture path (canvas -> stream -> video -> 64x48),
 * using `illuminationInvariantDiff`:
 *
 *   static board ................ 0.00
 *   lights dimmed 40 levels ..... 0.00   (a raw diff reads 40 here)
 *   frame-transition artifact ... 1.50
 *   half a line written ......... 1.49
 *   one full new line ........... 4.95
 *
 * So `changeThreshold` sits above the artifact/partial band and well below a
 * real edit. The scale is subtle because at 64x48 a marker stroke is averaged
 * against a lot of white board. Keep `motionThreshold` just above sensor noise
 * or slow writing reads as stillness and gets captured mid-stroke.
 */
export const DEFAULT_GATE: GateConfig = {
  motionThreshold: 0.5,
  changeThreshold: 2.5,
  settleMs: 1500,
};

/** What the gate is doing right now — surfaced in the UI so thresholds are tunable by eye. */
export type GateState = "moving" | "settling" | "quiet";

export interface GateResult {
  /** True on the single tick where a frame should be sent upstream. */
  send: boolean;
  state: GateState;
  /** Diff against the previous tick. High = someone is writing / walking past. */
  motion: number;
  /** Diff against the last frame we actually sent. High = the board says something new. */
  change: number;
  /** How long the board has been still, in ms. */
  stillMs: number;
}

/** Convert RGBA canvas pixels to a compact grayscale buffer (Rec. 601 luma). */
export function toGrayscale(rgba: Uint8ClampedArray | Uint8Array): Uint8Array {
  const out = new Uint8Array(rgba.length / 4);
  for (let i = 0, p = 0; p < out.length; i += 4, p++) {
    out[p] = (rgba[i] * 77 + rgba[i + 1] * 150 + rgba[i + 2] * 29) >> 8;
  }
  return out;
}

/** Mean absolute per-pixel difference between two equally sized thumbnails. */
export function meanAbsDiff(a: Uint8Array, b: Uint8Array): number {
  assertSameSize(a, b);
  let total = 0;
  for (let i = 0; i < a.length; i++) total += Math.abs(a[i] - b[i]);
  return total / a.length;
}

/**
 * Mean absolute difference after removing each frame's average brightness.
 *
 * This is the metric the gate actually runs on. A raw diff treats a cloud
 * passing the window, or the webcam's auto-exposure hunting, as full-frame
 * motion — which would keep the board from ever settling and would burn a
 * vision call every time the lights shifted. Centring each frame makes uniform
 * illumination changes invisible while leaving ink perfectly visible (§3.2).
 */
export function illuminationInvariantDiff(a: Uint8Array, b: Uint8Array): number {
  assertSameSize(a, b);
  const meanA = mean(a);
  const meanB = mean(b);
  let total = 0;
  for (let i = 0; i < a.length; i++) {
    total += Math.abs(a[i] - meanA - (b[i] - meanB));
  }
  return total / a.length;
}

function mean(buf: Uint8Array): number {
  let total = 0;
  for (let i = 0; i < buf.length; i++) total += buf[i];
  return total / buf.length;
}

function assertSameSize(a: Uint8Array, b: Uint8Array): void {
  if (a.length !== b.length) {
    throw new Error(`thumbnail size mismatch: ${a.length} vs ${b.length}`);
  }
}

export class SettleGate {
  private cfg: GateConfig;
  private prev: Uint8Array | null = null;
  private lastSent: Uint8Array | null = null;
  private stillSince: number | null = null;

  constructor(cfg: Partial<GateConfig> = {}) {
    this.cfg = { ...DEFAULT_GATE, ...cfg };
  }

  /**
   * Feed one downscaled frame. Returns whether it should be sent upstream.
   * `now` is injected rather than read from Date.now() so tests can drive time.
   */
  push(thumb: Uint8Array, now: number): GateResult {
    const motion = this.prev ? illuminationInvariantDiff(this.prev, thumb) : 0;
    this.prev = thumb;

    if (motion > this.cfg.motionThreshold) {
      this.stillSince = null;
    } else if (this.stillSince === null) {
      this.stillSince = now;
    }

    const stillMs = this.stillSince === null ? 0 : now - this.stillSince;
    // No baseline yet means the very first settled view is always worth sending.
    const change = this.lastSent ? illuminationInvariantDiff(this.lastSent, thumb) : Infinity;

    const settled = this.stillSince !== null && stillMs >= this.cfg.settleMs;
    const send = settled && change > this.cfg.changeThreshold;
    if (send) this.markSent(thumb);

    const state: GateState = this.stillSince === null ? "moving" : settled ? "quiet" : "settling";
    return { send, state, motion, change, stillMs };
  }

  /**
   * Adopt `thumb` as the new baseline without going through the gate — used by
   * the manual "capture now" button so it doesn't immediately re-trigger.
   */
  markSent(thumb: Uint8Array): void {
    this.lastSent = thumb;
  }

  /** Retune while running, so thresholds can be dialled in against a live board. */
  setConfig(patch: Partial<GateConfig>): void {
    this.cfg = { ...this.cfg, ...patch };
  }

  reset(): void {
    this.prev = null;
    this.lastSent = null;
    this.stillSince = null;
  }
}
