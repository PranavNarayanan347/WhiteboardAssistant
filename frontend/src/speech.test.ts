import { beforeEach, describe, expect, it, vi } from "vitest";
import { StreamingSpeaker } from "./speech";
import { floatToPcm16, resample } from "./useMic";

/** Minimal speechSynthesis stand-in that records what got spoken, in order. */
function installSpeechSynthesis(): string[] {
  const spoken: string[] = [];
  vi.stubGlobal("SpeechSynthesisUtterance", class {
    text: string;
    rate = 1;
    onend: (() => void) | null = null;
    constructor(text: string) {
      this.text = text;
    }
  });
  vi.stubGlobal("window", {
    speechSynthesis: {
      speaking: false,
      pending: false,
      speak: (u: { text: string }) => spoken.push(u.text),
      cancel: () => spoken.push("<cancel>"),
    },
    SpeechSynthesisUtterance: globalThis.SpeechSynthesisUtterance,
  });
  return spoken;
}

describe("StreamingSpeaker", () => {
  let spoken: string[];

  beforeEach(() => {
    spoken = installSpeechSynthesis();
  });

  it("speaks a sentence as soon as it completes, not at the end", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("You've got trial and paid");
    expect(spoken).toEqual([]); // no sentence boundary yet

    speaker.push(", but nothing forcing the jump. ");
    expect(spoken).toEqual(["You've got trial and paid, but nothing forcing the jump."]);
  });

  it("speaks each sentence separately as the stream arrives", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("First point here. Second point here. ");
    expect(spoken).toEqual(["First point here.", "Second point here."]);
  });

  it("flush speaks a trailing fragment with no terminal punctuation", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("no full stop on this one");
    expect(spoken).toEqual([]);
    speaker.flush();
    expect(spoken).toEqual(["no full stop on this one"]);
  });

  it("flush on an empty buffer says nothing", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("All done. ");
    spoken.length = 0;
    speaker.flush();
    expect(spoken).toEqual([]);
  });

  it("does not stall forever on a long unpunctuated clause", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("word ".repeat(60));
    expect(spoken.length).toBeGreaterThan(0);
    expect(spoken[0]).not.toMatch(/wor$/); // never cut mid-word
  });

  it("handles a question mark followed by a quote", () => {
    const speaker = new StreamingSpeaker();
    speaker.push('They asked "what now?" and moved on. ');
    expect(spoken).toEqual(['They asked "what now?"', "and moved on."]);
  });

  it("cancel clears pending text so it is never spoken later", () => {
    const speaker = new StreamingSpeaker();
    speaker.push("half a thought");
    speaker.cancel();
    spoken.length = 0;
    speaker.flush();
    expect(spoken).toEqual([]);
  });
});

describe("mic audio conversion", () => {
  it("encodes float samples as little-endian PCM16", () => {
    const view = new DataView(floatToPcm16(Float32Array.from([0, 1, -1])));
    expect(view.getInt16(0, true)).toBe(0);
    expect(view.getInt16(2, true)).toBe(32767);
    expect(view.getInt16(4, true)).toBe(-32768);
  });

  it("clamps samples outside [-1, 1] instead of wrapping", () => {
    const view = new DataView(floatToPcm16(Float32Array.from([2.5, -2.5])));
    expect(view.getInt16(0, true)).toBe(32767);
    expect(view.getInt16(2, true)).toBe(-32768);
  });

  it("resamples 48 kHz down to 16 kHz", () => {
    const input = Float32Array.from({ length: 480 }, (_, i) => Math.sin(i / 10));
    expect(resample(input, 48000, 16000).length).toBe(160);
  });

  it("passes through when rates already match", () => {
    const input = Float32Array.from([0.1, 0.2, 0.3]);
    expect(resample(input, 16000, 16000)).toBe(input);
  });
});
