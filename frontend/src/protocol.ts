// Mirror of backend/app/protocol.py (spec §4).

export interface Region {
  id: string;
  type: "text" | "list" | "table" | "diagram" | "sticky";
  content: string;
  bbox?: [number, number, number, number];
}

export interface BoardState {
  ts: number;
  summary: string;
  regions: Region[];
  raw_transcription: string;
}

export type ServerMessage =
  | {
      type: "ready";
      session_id: string;
      ts: number;
      proactive: boolean;
      mode_name: string;
    }
  | { type: "mode"; proactive: boolean; name: string; spoken: boolean }
  | { type: "pong"; ts: number }
  | { type: "status"; stage: string; state: string; detail?: string }
  | { type: "board_state"; board_state: BoardState }
  | {
      type: "insight";
      speak: boolean;
      category: string;
      text: string;
      confidence: number;
      references: string[];
      ts: number;
    }
  | { type: "transcript"; final: boolean; text: string }
  | {
      type: "answer";
      reply_to: string;
      text: string;
      references: string[];
      final: boolean;
    }
  | { type: "error"; message: string; ts: number };

export type ClientMessage =
  | { type: "hello"; session_id?: string }
  | { type: "ping" }
  | { type: "frame"; session_id?: string; ts: number; image: string; manual?: boolean }
  | { type: "voice_start"; session_id?: string; ts: number; sample_rate: number }
  | { type: "voice_chunk"; session_id?: string; audio: string }
  | { type: "voice_end"; session_id?: string }
  | { type: "set_mode"; session_id?: string; proactive: boolean };
