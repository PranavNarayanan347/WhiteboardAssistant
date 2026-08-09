import { describe, expect, it } from "vitest";
import {
  DEFAULT_GATE,
  SettleGate,
  THUMB_H,
  THUMB_W,
  illuminationInvariantDiff,
  meanAbsDiff,
  toGrayscale,
} from "./frameGate";

const SIZE = THUMB_W * THUMB_H;

/** A uniform thumbnail at the given brightness. */
const flat = (value: number) => new Uint8Array(SIZE).fill(value);

/** A thumbnail with `pixels` pixels darkened by `delta` — stands in for ink on a board. */
function withMarks(base: number, pixels: number, delta = 200): Uint8Array {
  const thumb = flat(base);
  for (let i = 0; i < pixels; i++) thumb[i] = Math.max(0, base - delta);
  return thumb;
}

/** Uniformly darken a thumbnail — the lights going down, nothing else changing. */
const dim = (thumb: Uint8Array, by: number) => Uint8Array.from(thumb, (v) => v - by);

describe("toGrayscale", () => {
  it("collapses RGBA to one luma byte per pixel", () => {
    const rgba = new Uint8ClampedArray([255, 255, 255, 255, 0, 0, 0, 255]);
    expect(Array.from(toGrayscale(rgba))).toEqual([255, 0]);
  });

  it("weights green most heavily", () => {
    const rgba = new Uint8ClampedArray([255, 0, 0, 255, 0, 255, 0, 255]);
    const [red, green] = toGrayscale(rgba);
    expect(green).toBeGreaterThan(red);
  });
});

describe("meanAbsDiff", () => {
  it("is zero for identical buffers", () => {
    expect(meanAbsDiff(flat(120), flat(120))).toBe(0);
  });

  it("equals the uniform offset", () => {
    expect(meanAbsDiff(flat(100), flat(110))).toBeCloseTo(10);
  });

  it("rejects mismatched sizes", () => {
    expect(() => meanAbsDiff(new Uint8Array(4), new Uint8Array(8))).toThrow(/mismatch/);
  });
});

describe("illuminationInvariantDiff", () => {
  it("is blind to a uniform brightness shift", () => {
    expect(illuminationInvariantDiff(flat(100), flat(140))).toBeCloseTo(0);
  });

  it("is blind to the lights dimming over a written board", () => {
    const board = withMarks(200, 800, 170); // ink at 30, so dimming won't clamp
    const dimmed = dim(board, 25);
    expect(meanAbsDiff(board, dimmed)).toBeCloseTo(25); // a raw diff is fooled
    expect(illuminationInvariantDiff(board, dimmed)).toBeCloseTo(0);
  });

  it("still sees ink appear", () => {
    expect(illuminationInvariantDiff(flat(200), withMarks(200, 800))).toBeGreaterThan(10);
  });
});

describe("SettleGate", () => {
  const tick = 500; // 2 fps

  it("sends the first settled view even with no baseline", () => {
    const gate = new SettleGate();
    const board = flat(200);
    let result = gate.push(board, 0);
    expect(result.send).toBe(false);
    expect(result.state).toBe("settling");

    result = gate.push(board, 1000);
    expect(result.send).toBe(false);

    result = gate.push(board, 1500);
    expect(result.send).toBe(true);
    expect(result.state).toBe("quiet");
  });

  it("stays silent while the board is unchanged", () => {
    const gate = new SettleGate();
    const board = flat(200);
    let sends = 0;
    for (let t = 0; t <= 10_000; t += tick) {
      if (gate.push(board, t).send) sends++;
    }
    expect(sends).toBe(1);
  });

  it("does not send mid-stroke — only after motion stops", () => {
    const gate = new SettleGate();
    gate.markSent(flat(200)); // pretend we already captured the blank board

    // Someone writes: the board changes on every tick for 3 seconds.
    let t = 0;
    let sentDuringWriting = 0;
    for (let i = 1; i <= 6; i++) {
      t += tick;
      if (gate.push(withMarks(200, i * 120), t).send) sentDuringWriting++;
    }
    expect(sentDuringWriting).toBe(0);

    // They step back. Stillness is first *observed* one tick after the last
    // stroke, so the 1.5s window runs from there — nothing fires before it.
    const final = withMarks(200, 720);
    for (let i = 0; i < 3; i++) {
      t += tick;
      expect(gate.push(final, t).send).toBe(false);
    }
    t += tick;
    const settled = gate.push(final, t);
    expect(settled.send).toBe(true);
    expect(settled.stillMs).toBeGreaterThanOrEqual(DEFAULT_GATE.settleMs);
  });

  it("ignores sensor noise below the motion threshold", () => {
    const gate = new SettleGate();
    const board = flat(200);
    gate.markSent(board);

    let sends = 0;
    let maxMotion = 0;
    for (let t = 0; t <= 20_000; t += tick) {
      // Speckle noise on ~30% of pixels: real, but under motionThreshold, so
      // the board still reads as still and the *change* gate is what holds.
      const noisy = Uint8Array.from(board, (v) => (Math.random() < 0.3 ? v + 1 : v));
      const result = gate.push(noisy, t);
      maxMotion = Math.max(maxMotion, result.motion);
      if (result.send) sends++;
    }
    expect(maxMotion).toBeLessThan(DEFAULT_GATE.motionThreshold);
    expect(sends).toBe(0);
  });

  it("ignores a change too small to be meaningful", () => {
    const gate = new SettleGate();
    const board = flat(200);
    gate.markSent(board);

    // A handful of marked pixels: real, but under changeThreshold.
    const barelyDifferent = withMarks(200, 6);
    let sends = 0;
    for (let t = 0; t <= 10_000; t += tick) {
      if (gate.push(barelyDifferent, t).send) sends++;
    }
    expect(sends).toBe(0);
  });

  it("re-arms so a second edit also fires", () => {
    const gate = new SettleGate();
    gate.markSent(flat(200));
    const settle = (thumb: Uint8Array, from: number) => {
      let last = false;
      for (let t = from; t < from + 2500; t += tick) last = gate.push(thumb, t).send || last;
      return last;
    };
    expect(settle(withMarks(200, 800), 0)).toBe(true);
    expect(settle(withMarks(200, 1600), 5000)).toBe(true);
  });

  it("does not burn a vision call when the lighting changes", () => {
    const gate = new SettleGate();
    const board = withMarks(200, 800, 170);
    gate.markSent(board);

    // Someone dims the lights: same board, every pixel darker.
    const dimmed = dim(board, 25);
    let sends = 0;
    for (let t = 0; t <= 10_000; t += tick) if (gate.push(dimmed, t).send) sends++;
    expect(sends).toBe(0);
  });

  it("treats a person walking past as motion, not a new board", () => {
    const gate = new SettleGate();
    const board = withMarks(200, 800);
    gate.markSent(board);

    // Three ticks of a large transient occlusion, then the same board returns.
    let sends = 0;
    let t = 0;
    for (const frame of [flat(40), flat(60), flat(40)]) {
      t += tick;
      if (gate.push(frame, t).send) sends++;
    }
    for (let i = 0; i < 6; i++) {
      t += tick;
      if (gate.push(board, t).send) sends++;
    }
    expect(sends).toBe(0);
  });

  it("honours retuned thresholds mid-session", () => {
    const gate = new SettleGate();
    const board = flat(200);
    gate.markSent(board);
    const small = withMarks(200, 6); // under the default changeThreshold

    let sends = 0;
    for (let t = 0; t <= 3000; t += tick) if (gate.push(small, t).send) sends++;
    expect(sends).toBe(0);

    gate.setConfig({ changeThreshold: 0.5 });
    for (let t = 3500; t <= 6000; t += tick) if (gate.push(small, t).send) sends++;
    expect(sends).toBe(1);
  });

  it("reset clears the baseline", () => {
    const gate = new SettleGate();
    const board = flat(200);
    gate.markSent(board);
    gate.reset();
    let sends = 0;
    for (let t = 0; t <= 3000; t += tick) if (gate.push(board, t).send) sends++;
    expect(sends).toBe(1);
  });
});
