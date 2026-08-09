import { useCallback, useEffect, useRef, useState } from "react";
import { DEFAULT_GATE, SettleGate, THUMB_H, THUMB_W, toGrayscale } from "./frameGate";
import type { GateConfig, GateState } from "./frameGate";

/** Grab cadence (spec §3.1). Cheap: only the 64x48 thumbnail is built per tick. */
const TICK_MS = 500;
/** Frames are downscaled to at most this height before JPEG encoding — 4K is wasted tokens. */
const MAX_HEIGHT = 720;
const JPEG_QUALITY = 0.7;

export interface CaptureStats {
  state: GateState;
  motion: number;
  /** null before any frame has been sent — there is no baseline to compare against. */
  change: number | null;
  sent: number;
}

const IDLE_STATS: CaptureStats = { state: "moving", motion: 0, change: null, sent: 0 };

export interface Capture {
  videoRef: React.RefObject<HTMLVideoElement>;
  active: boolean;
  error: string | null;
  stats: CaptureStats;
  /** Data URL of the most recent frame actually sent upstream. */
  lastFrame: string | null;
  thresholds: GateConfig;
  setThresholds: (patch: Partial<GateConfig>) => void;
  start: () => void;
  stop: () => void;
  captureNow: () => void;
}

/**
 * Camera capture plus the §3.2 gate: grabs at 2 fps, but only hands a frame to
 * `onFrame` once the board has meaningfully changed *and* settled.
 */
export function useCapture(onFrame: (jpegBase64: string, manual: boolean) => void): Capture {
  const videoRef = useRef<HTMLVideoElement>(null!);
  const streamRef = useRef<MediaStream | null>(null);
  const gateRef = useRef(new SettleGate());
  const thumbCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const fullCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const sentRef = useRef(0);

  const [active, setActive] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [stats, setStats] = useState<CaptureStats>(IDLE_STATS);
  const [lastFrame, setLastFrame] = useState<string | null>(null);
  const [thresholds, setThresholdState] = useState<GateConfig>(DEFAULT_GATE);

  const setThresholds = useCallback((patch: Partial<GateConfig>) => {
    gateRef.current.setConfig(patch);
    setThresholdState((prev) => ({ ...prev, ...patch }));
  }, []);

  const onFrameRef = useRef(onFrame);
  onFrameRef.current = onFrame;

  const canvas = (ref: React.MutableRefObject<HTMLCanvasElement | null>) => {
    if (!ref.current) ref.current = document.createElement("canvas");
    return ref.current;
  };

  /** Downscaled grayscale view used only for change detection. */
  const grabThumb = useCallback((video: HTMLVideoElement): Uint8Array | null => {
    const el = canvas(thumbCanvasRef);
    el.width = THUMB_W;
    el.height = THUMB_H;
    const ctx = el.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, THUMB_W, THUMB_H);
    return toGrayscale(ctx.getImageData(0, 0, THUMB_W, THUMB_H).data);
  }, []);

  /** Full-quality (but 720p-capped) JPEG that actually goes over the wire. */
  const grabJpeg = useCallback((video: HTMLVideoElement): string | null => {
    const scale = Math.min(1, MAX_HEIGHT / video.videoHeight);
    const el = canvas(fullCanvasRef);
    el.width = Math.round(video.videoWidth * scale);
    el.height = Math.round(video.videoHeight * scale);
    const ctx = el.getContext("2d");
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, el.width, el.height);
    return el.toDataURL("image/jpeg", JPEG_QUALITY);
  }, []);

  const emit = useCallback(
    (video: HTMLVideoElement, manual: boolean) => {
      const dataUrl = grabJpeg(video);
      if (!dataUrl) return;
      sentRef.current += 1;
      setLastFrame(dataUrl);
      onFrameRef.current(dataUrl.slice(dataUrl.indexOf(",") + 1), manual);
    },
    [grabJpeg],
  );

  const start = useCallback(() => {
    setError(null);
    navigator.mediaDevices
      .getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false,
      })
      .then((stream) => {
        streamRef.current = stream;
        gateRef.current.reset();
        sentRef.current = 0;
        setStats(IDLE_STATS);
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          void videoRef.current.play();
        }
        setActive(true);
      })
      .catch((err: unknown) => {
        setError(err instanceof Error ? err.message : String(err));
        setActive(false);
      });
  }, []);

  const stop = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    setActive(false);
    setStats(IDLE_STATS);
  }, []);

  /** Safety net for when the auto gate misjudges a board (spec §9, open decision 4). */
  const captureNow = useCallback(() => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return;
    const thumb = grabThumb(video);
    if (thumb) gateRef.current.markSent(thumb);
    emit(video, true);
    setStats((prev) => ({ ...prev, sent: sentRef.current }));
  }, [emit, grabThumb]);

  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => {
      const video = videoRef.current;
      if (!video || !video.videoWidth) return;

      const thumb = grabThumb(video);
      if (!thumb) return;

      const result = gateRef.current.push(thumb, performance.now());
      if (result.send) emit(video, false);
      setStats({
        state: result.state,
        motion: result.motion,
        change: Number.isFinite(result.change) ? result.change : null,
        sent: sentRef.current,
      });
    }, TICK_MS);
    return () => window.clearInterval(id);
  }, [active, emit, grabThumb]);

  // Release the camera if the component goes away with the stream still open.
  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), []);

  return {
    videoRef,
    active,
    error,
    stats,
    lastFrame,
    thresholds,
    setThresholds,
    start,
    stop,
    captureNow,
  };
}
