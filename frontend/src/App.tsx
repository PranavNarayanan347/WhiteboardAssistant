import { useCallback, useEffect, useRef, useState } from "react";
import { useSocket } from "./useSocket";
import { useCapture } from "./useCapture";
import { useMic } from "./useMic";
import { StreamingSpeaker } from "./speech";
import type { BoardState, ServerMessage } from "./protocol";

interface LogEntry {
  id: number;
  at: string;
  text: string;
}

interface Card {
  id: number;
  at: string;
  category: string;
  text: string;
  references: string[];
}

let nextId = 0;

export default function App() {
  const [log, setLog] = useState<LogEntry[]>([]);
  const [board, setBoard] = useState<BoardState | null>(null);
  const [cards, setCards] = useState<Card[]>([]);
  const [proactive, setProactive] = useState(true);
  const [transcript, setTranscript] = useState<string | null>(null);
  const [reply, setReply] = useState<string | null>(null);
  const speakerRef = useRef<StreamingSpeaker>(null!);
  if (speakerRef.current === null) speakerRef.current = new StreamingSpeaker();

  const dismiss = useCallback((id: number) => {
    setCards((prev) => prev.filter((card) => card.id !== id));
  }, []);

  const append = useCallback((text: string) => {
    setLog((prev) =>
      [{ id: nextId++, at: new Date().toLocaleTimeString(), text }, ...prev].slice(0, 100),
    );
  }, []);

  const onMessage = useCallback(
    (msg: ServerMessage) => {
      switch (msg.type) {
        case "ready":
          append(`session ${msg.session_id} — ${msg.mode_name}`);
          setProactive(msg.proactive);
          break;
        case "mode":
          setProactive(msg.proactive);
          append(`mode: ${msg.name}${msg.spoken ? " (by voice)" : ""}`);
          break;
        case "status":
          append(`${msg.stage}: ${msg.state}${msg.detail ? ` — ${msg.detail}` : ""}`);
          break;
        case "board_state":
          setBoard(msg.board_state);
          break;
        case "insight":
          setCards((prev) => [
            {
              id: nextId++,
              at: new Date().toLocaleTimeString(),
              category: msg.category,
              text: msg.text,
              references: msg.references,
            },
            ...prev,
          ]);
          break;
        case "transcript":
          setTranscript(msg.text);
          break;
        case "answer":
          if (msg.final) {
            speakerRef.current.flush();
          } else {
            setReply((prev) => (prev ?? "") + msg.text);
            speakerRef.current.push(msg.text);
          }
          break;
        case "error":
          append(`error — ${msg.message}`);
          break;
        default:
          append(msg.type);
      }
    },
    [append],
  );

  const { state, sessionId, send } = useSocket(onMessage);

  const mic = useMic({
    onStart: useCallback(() => {
      // A new question cancels whatever the last answer was still saying.
      speakerRef.current.cancel();
      setTranscript(null);
      setReply(null);
      send({ type: "voice_start", ts: Date.now() / 1000, sample_rate: 16000 });
    }, [send]),
    onChunk: useCallback((audio: string) => send({ type: "voice_chunk", audio }), [send]),
    onEnd: useCallback(() => send({ type: "voice_end" }), [send]),
  });

  // Hold space to talk, as long as focus isn't in one of the tuning inputs.
  const { start: micStart, stop: micStop } = mic;
  useEffect(() => {
    const isTyping = () => document.activeElement?.tagName === "INPUT";
    const down = (e: KeyboardEvent) => {
      if (e.code !== "Space" || e.repeat || isTyping()) return;
      e.preventDefault();
      micStart();
    };
    const up = (e: KeyboardEvent) => {
      if (e.code !== "Space" || isTyping()) return;
      e.preventDefault();
      micStop();
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, [micStart, micStop]);

  const onFrame = useCallback(
    (image: string, manual: boolean) => {
      const ok = send({ type: "frame", ts: Date.now() / 1000, image, manual });
      append(
        ok
          ? `frame sent (${manual ? "manual" : "settled"}, ${Math.round(image.length / 1365)} KB)`
          : "frame dropped — socket closed",
      );
    },
    [send, append],
  );

  const cam = useCapture(onFrame);

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="mark" />
          Whiteboard Copilot
        </div>
        <div className="topbar__right">
          {/* Same switch the spoken command flips — say "stop interrupting me". */}
          <div
            className="modeswitch"
            role="group"
            aria-label="When it speaks"
            title='Switch by voice too — try "stop interrupting me" or "you can jump in whenever"'
          >
            <button
              className={proactive ? "on" : ""}
              onClick={() => send({ type: "set_mode", proactive: true })}
            >
              Ambient
            </button>
            <button
              className={!proactive ? "on" : ""}
              onClick={() => send({ type: "set_mode", proactive: false })}
            >
              Ask-only
            </button>
          </div>
          <div className={`conn conn--${state}`}>
            <span className="dot" />
            {state === "open" ? (sessionId ?? "connected") : state}
          </div>
        </div>
      </header>

      <main className="stage">
        <div className="viewport">
          <video ref={cam.videoRef} autoPlay playsInline muted />
          {!cam.active && (
            <div className="overlay">
              <p>{cam.error ?? "Point a camera at the whiteboard."}</p>
              <button className="primary" onClick={cam.start}>
                Start camera
              </button>
            </div>
          )}
          {cam.active && <GateBadge state={cam.stats.state} />}
        </div>

        <div className="controls">
          <button onClick={cam.active ? cam.stop : cam.start}>
            {cam.active ? "Stop camera" : "Start camera"}
          </button>
          <button onClick={cam.captureNow} disabled={!cam.active}>
            Capture now
          </button>
          <button
            className={`ptt ${mic.state === "recording" ? "ptt--live" : ""}`}
            onPointerDown={mic.start}
            onPointerUp={mic.stop}
            onPointerLeave={mic.stop}
            title="Hold to talk (or hold Space)"
          >
            {mic.state === "recording" ? "Listening…" : "Hold to talk"}
          </button>
          <div className="readout">
            <Metric label="motion" value={cam.stats.motion} />
            <Metric label="change" value={cam.stats.change} />
            <Metric label="sent" value={cam.stats.sent} digits={0} />
          </div>
        </div>

        {/* Thresholds are board-, camera- and lighting-specific (§9) — watch the
            live motion/change numbers above and dial these in against them. */}
        <div className="tuning">
          <Threshold
            label="motion &lt;"
            title="Below this, the board counts as still"
            value={cam.thresholds.motionThreshold}
            onChange={(motionThreshold) => cam.setThresholds({ motionThreshold })}
          />
          <Threshold
            label="change &gt;"
            title="Diff vs the last sent frame needed to count as meaningful"
            value={cam.thresholds.changeThreshold}
            onChange={(changeThreshold) => cam.setThresholds({ changeThreshold })}
          />
          <Threshold
            label="settle ms"
            title="How long stillness must hold before capture"
            value={cam.thresholds.settleMs}
            step={250}
            max={5000}
            onChange={(settleMs) => cam.setThresholds({ settleMs })}
          />
        </div>
      </main>

      <aside className="panel">
        {(transcript || reply || mic.state === "recording") && (
          <>
            <h2>Voice</h2>
            <div className="turn">
              <p className="turn__query">
                {mic.state === "recording"
                  ? "Listening…"
                  : (transcript ?? "…")}
              </p>
              {reply && <p className="turn__reply">{reply}</p>}
            </div>
          </>
        )}

        {mic.error && <p className="quiet">Mic unavailable — {mic.error}</p>}

        <h2>Insights</h2>
        {cards.length === 0 ? (
          <p className="quiet">
            {proactive
              ? "Quiet. It only speaks when it has something."
              : "Ask-only — it's watching, but won't interject."}
          </p>
        ) : (
          <ul className="cards">
            {cards.map((card) => (
              <li key={card.id} className="card">
                <div className="card__head">
                  <span className={`chip chip--${card.category}`}>{card.category}</span>
                  <time>{card.at}</time>
                  <button className="dismiss" onClick={() => dismiss(card.id)} title="Dismiss">
                    ×
                  </button>
                </div>
                <p>{card.text}</p>
                {card.references.length > 0 && (
                  <div className="refs">{card.references.join(" · ")}</div>
                )}
              </li>
            ))}
          </ul>
        )}

        {cam.lastFrame && (
          <>
            <h2>Last frame sent</h2>
            <img className="thumb" src={cam.lastFrame} alt="most recent captured frame" />
          </>
        )}

        {board && <BoardReadout board={board} />}

        <h2>Session</h2>
        <ul className="log">
          {log.map((entry) => (
            <li key={entry.id}>
              <time>{entry.at}</time>
              <span>{entry.text}</span>
            </li>
          ))}
          {log.length === 0 && <li className="empty">Waiting for the backend…</li>}
        </ul>
      </aside>
    </div>
  );
}

/** What perception actually read — the thing to eyeball when handwriting is messy. */
function BoardReadout({ board }: { board: BoardState }) {
  return (
    <>
      <h2>Board state</h2>
      <p className="summary">{board.summary}</p>
      <ul className="regions">
        {board.regions.map((region) => (
          <li key={region.id}>
            <span className="tag">{region.type}</span>
            {region.content}
          </li>
        ))}
      </ul>
      {board.raw_transcription && (
        <details className="raw">
          <summary>Raw transcription</summary>
          <pre>{board.raw_transcription}</pre>
        </details>
      )}
    </>
  );
}

function GateBadge({ state }: { state: string }) {
  const copy: Record<string, string> = {
    moving: "board changing",
    settling: "settling…",
    quiet: "watching",
  };
  return (
    <div className={`badge badge--${state}`}>
      <span className="dot" />
      {copy[state] ?? state}
    </div>
  );
}

function Metric({
  label,
  value,
  digits = 1,
}: {
  label: string;
  value: number | null;
  digits?: number;
}) {
  return (
    <span className="metric">
      <em>{label}</em>
      {value === null ? "—" : value.toFixed(digits)}
    </span>
  );
}

function Threshold({
  label,
  title,
  value,
  onChange,
  step = 0.1,
  max = 20,
}: {
  label: string;
  title: string;
  value: number;
  onChange: (value: number) => void;
  step?: number;
  max?: number;
}) {
  return (
    <label className="threshold" title={title}>
      <span>{label}</span>
      <input
        type="number"
        min={0}
        max={max}
        step={step}
        value={value}
        onChange={(e) => {
          const next = Number(e.target.value);
          if (Number.isFinite(next)) onChange(next);
        }}
      />
    </label>
  );
}
