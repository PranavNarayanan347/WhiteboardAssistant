import { useCallback, useEffect, useRef, useState } from "react";
import type { ClientMessage, ServerMessage } from "./protocol";

export type ConnectionState = "connecting" | "open" | "closed";

const RECONNECT_MS = 1500;

/**
 * One long-lived WebSocket to the backend, with reconnect. Every server push
 * (board state, insight cards, transcripts, answers) arrives through `onMessage`.
 */
export function useSocket(onMessage: (msg: ServerMessage) => void) {
  const [state, setState] = useState<ConnectionState>("connecting");
  const [sessionId, setSessionId] = useState<string | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const retryRef = useRef<number | null>(null);

  // Keep the latest handler without re-opening the socket on every render.
  const handlerRef = useRef(onMessage);
  handlerRef.current = onMessage;

  useEffect(() => {
    let disposed = false;

    const connect = () => {
      if (disposed) return;
      const proto = location.protocol === "https:" ? "wss:" : "ws:";
      const ws = new WebSocket(`${proto}//${location.host}/ws`);
      wsRef.current = ws;
      setState("connecting");

      ws.onopen = () => {
        if (disposed) {
          ws.close();
          return;
        }
        setState("open");
        ws.send(JSON.stringify({ type: "hello" } satisfies ClientMessage));
      };

      ws.onmessage = (event) => {
        if (disposed) return;
        let msg: ServerMessage;
        try {
          msg = JSON.parse(event.data);
        } catch {
          console.warn("unparseable server message", event.data);
          return;
        }
        if (msg.type === "ready") setSessionId(msg.session_id);
        handlerRef.current(msg);
      };

      ws.onclose = () => {
        // A superseded socket (StrictMode remount, or a reconnect that already
        // landed) must not clear the ref that now points at the live one.
        if (wsRef.current !== ws) return;
        wsRef.current = null;
        if (disposed) return;
        setState("closed");
        retryRef.current = window.setTimeout(connect, RECONNECT_MS);
      };

      ws.onerror = () => ws.close();
    };

    connect();
    return () => {
      disposed = true;
      if (retryRef.current) window.clearTimeout(retryRef.current);
      wsRef.current?.close();
    };
  }, []);

  const send = useCallback((msg: ClientMessage) => {
    const ws = wsRef.current;
    if (ws?.readyState !== WebSocket.OPEN) return false;
    ws.send(JSON.stringify(msg));
    return true;
  }, []);

  return { state, sessionId, send };
}
