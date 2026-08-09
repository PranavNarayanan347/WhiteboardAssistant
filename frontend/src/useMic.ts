import { useCallback, useEffect, useRef, useState } from "react";

/** Whisper's native rate. Resampling here keeps the wire small and the backend simple. */
const TARGET_RATE = 16000;
const FRAME_SIZE = 2048;

export type MicState = "idle" | "recording" | "denied";

export interface Mic {
  state: MicState;
  error: string | null;
  start: () => void;
  stop: () => void;
}

/** Float32 [-1,1] -> little-endian PCM16, the format the backend expects. */
export function floatToPcm16(input: Float32Array): ArrayBuffer {
  const out = new DataView(new ArrayBuffer(input.length * 2));
  for (let i = 0; i < input.length; i++) {
    const clamped = Math.max(-1, Math.min(1, input[i]));
    out.setInt16(i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
  }
  return out.buffer;
}

/** Cheap linear resample to 16 kHz — mic hardware usually runs at 44.1/48 kHz. */
export function resample(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input;
  const ratio = fromRate / toRate;
  const out = new Float32Array(Math.floor(input.length / ratio));
  for (let i = 0; i < out.length; i++) {
    const at = i * ratio;
    const lower = Math.floor(at);
    const upper = Math.min(lower + 1, input.length - 1);
    out[i] = input[lower] + (input[upper] - input[lower]) * (at - lower);
  }
  return out;
}

function toBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  // Chunked so a long utterance can't blow the argument limit.
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary);
}

/**
 * Push-to-talk mic capture (spec §3.3). The stream opens on press and closes on
 * release — audio never leaves the device unless the user is holding the button.
 */
export function useMic(handlers: {
  onStart: () => void;
  onChunk: (base64Pcm: string) => void;
  onEnd: () => void;
}): Mic {
  const [state, setState] = useState<MicState>("idle");
  const [error, setError] = useState<string | null>(null);

  const streamRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const nodeRef = useRef<ScriptProcessorNode | null>(null);
  const recordingRef = useRef(false);

  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  const teardown = useCallback(() => {
    nodeRef.current?.disconnect();
    nodeRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    void contextRef.current?.close();
    contextRef.current = null;
  }, []);

  const start = useCallback(() => {
    if (recordingRef.current) return;
    recordingRef.current = true;
    setError(null);
    setState("recording");
    handlersRef.current.onStart();

    navigator.mediaDevices
      .getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
      })
      .then((stream) => {
        // The user may have released the button during the permission round-trip.
        if (!recordingRef.current) {
          stream.getTracks().forEach((t) => t.stop());
          return;
        }
        streamRef.current = stream;
        const context = new AudioContext();
        contextRef.current = context;

        const source = context.createMediaStreamSource(stream);
        const node = context.createScriptProcessor(FRAME_SIZE, 1, 1);
        nodeRef.current = node;

        node.onaudioprocess = (event) => {
          if (!recordingRef.current) return;
          const mono = event.inputBuffer.getChannelData(0);
          const downsampled = resample(mono, context.sampleRate, TARGET_RATE);
          handlersRef.current.onChunk(toBase64(floatToPcm16(downsampled)));
        };

        source.connect(node);
        // ScriptProcessor only pulls audio while connected to a destination;
        // a zeroed gain keeps it running without echoing the room back out.
        const silence = context.createGain();
        silence.gain.value = 0;
        node.connect(silence);
        silence.connect(context.destination);
      })
      .catch((err: unknown) => {
        recordingRef.current = false;
        setError(err instanceof Error ? err.message : String(err));
        setState("denied");
        handlersRef.current.onEnd();
      });
  }, []);

  const stop = useCallback(() => {
    if (!recordingRef.current) return;
    recordingRef.current = false;
    teardown();
    setState("idle");
    handlersRef.current.onEnd();
  }, [teardown]);

  useEffect(() => teardown, [teardown]);

  return { state, error, start, stop };
}
