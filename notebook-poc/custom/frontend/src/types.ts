// Shapes of the data exchanged with the Python backend (see backend/session.py
// and backend/agent.py for where each one is produced).

export type Output =
  | { output_type: "stream"; name: "stdout" | "stderr"; text: string }
  | {
      output_type: "display_data" | "execute_result";
      data: Record<string, string>;
      /** Per-MIME-type display hints, e.g. { "image/png": { width: 460, height: 416 } }. */
      metadata?: Record<string, { width?: number; height?: number }>;
    }
  | { output_type: "error"; ename: string; evalue: string; traceback: string[] };

export interface Cell {
  id: string;
  cell_type: "code" | "markdown";
  source: string;
  metadata: {
    exercise?: string;
    /** Prompts an instructor suggests for this exercise. */
    prompts?: string[];
    [key: string]: unknown;
  };
  outputs: Output[];
  execution_count: number | null;
  status: "idle" | "queued" | "running";
  run_by: "user" | "agent" | null;
  /** Source before the agent's pending edit; null when there is nothing to review. */
  agent_baseline: string | null;
  has_solution?: boolean;
  /** The source this cell last ran with; null if it has not run in this kernel. */
  executed_source: string | null;
  /** Instruction cells that came with the notebook cannot be edited, moved or deleted. */
  locked: boolean;
}

export interface Diagnostic {
  line: number;
  column: number;
  end_line: number;
  end_column: number;
  message: string;
  code: string;
  severity: "error" | "warning";
}

export type ChatItem =
  | { id: string; kind: "user"; text: string }
  | { id: string; kind: "assistant"; text: string; streaming: boolean }
  | {
      id: string;
      kind: "tool";
      name: string;
      input: Record<string, unknown>;
      status: "running" | "ok" | "error" | "cancelled";
      result?: string;
    }
  | { id: string; kind: "error"; text: string }
  | { id: string; kind: "turn_end"; duration_ms: number; cost_usd: number | null; interrupted: boolean };

export type KernelStatus = "starting" | "idle" | "busy" | "restarting";
