// Client-side mirror of the server's state, plus the actions the UI can take.
// The reducer applies events from the backend; actions send operations to it.

import { useEffect, useMemo, useReducer, useRef } from "react";
import { Connection } from "./connection";
import type { Cell, ChatItem, Diagnostic, KernelStatus } from "./types";

export interface State {
  connected: boolean;
  loaded: boolean;
  clientId: string;
  name: string;
  cells: Cell[];
  kernelStatus: KernelStatus;
  diagnostics: Record<string, Diagnostic[]>;
  chat: ChatItem[];
  agentRunning: boolean;
  savedAt: number | null;
  /** The most recent deletion, shown as a toast with an Undo button. */
  lastDeleted: { id: string; actor: "user" | "agent" } | null;
  /** Instructor mode: instruction cells are editable. */
  authoring: boolean;
  canUndo: boolean;
  canRedo: boolean;
}

const initialState: State = {
  connected: false,
  loaded: false,
  clientId: "",
  name: "",
  cells: [],
  kernelStatus: "starting",
  diagnostics: {},
  chat: [],
  agentRunning: false,
  savedAt: null,
  lastDeleted: null,
  authoring: false,
  canUndo: false,
  canRedo: false,
};

function updateCell(state: State, id: string, patch: Partial<Cell>): State {
  return { ...state, cells: state.cells.map((cell) => (cell.id === id ? { ...cell, ...patch } : cell)) };
}

function reducer(state: State, event: any): State {
  switch (event.type) {
    case "connected":
      return { ...state, connected: event.connected };
    case "init":
      return {
        ...state,
        loaded: true,
        clientId: event.client_id,
        name: event.notebook.name,
        cells: event.notebook.cells,
        kernelStatus: event.kernel_status,
        diagnostics: event.diagnostics,
        chat: event.chat,
        agentRunning: event.agent_running,
        authoring: event.authoring,
        canUndo: event.can_undo,
        canRedo: event.can_redo,
      };
    case "notebook":
      // Structural change (insert / delete / move / restart): take the server's list.
      return {
        ...state,
        cells: event.notebook.cells,
        kernelStatus: event.kernel_status,
        diagnostics: event.diagnostics,
        canUndo: event.can_undo,
        canRedo: event.can_redo,
      };
    case "history":
      return { ...state, canUndo: event.can_undo, canRedo: event.can_redo };
    case "cell_source":
      // Our own edits are already in local state; applying the echo could
      // overwrite characters typed since it was sent.
      if (event.origin === state.clientId) return updateCell(state, event.id, { agent_baseline: event.agent_baseline });
      return updateCell(state, event.id, { source: event.source, agent_baseline: event.agent_baseline });
    case "local_source":
      return updateCell(state, event.id, { source: event.source });
    case "cell_state":
      return updateCell(state, event.id, {
        outputs: event.outputs,
        execution_count: event.execution_count,
        status: event.status,
        run_by: event.run_by,
        executed_source: event.executed_source,
      });
    case "kernel":
      return { ...state, kernelStatus: event.status };
    case "diagnostics":
      return { ...state, diagnostics: event.diagnostics };
    case "saved":
      return { ...state, savedAt: event.at };
    case "chat_item": {
      const exists = state.chat.some((item) => item.id === event.item.id);
      const chat = exists
        ? state.chat.map((item) => (item.id === event.item.id ? event.item : item))
        : [...state.chat, event.item];
      return { ...state, chat };
    }
    case "chat_delta":
      return {
        ...state,
        chat: state.chat.map((item) =>
          item.id === event.id && item.kind === "assistant" ? { ...item, text: item.text + event.text } : item,
        ),
      };
    case "chat_reset":
      return { ...state, chat: [] };
    case "cell_deleted":
      return { ...state, lastDeleted: { id: event.id, actor: event.actor } };
    case "dismiss_deleted":
      return { ...state, lastDeleted: null };
    case "agent_state":
      return { ...state, agentRunning: event.running };
    default:
      return state;
  }
}

export interface Actions {
  editSource(id: string, source: string): void;
  run(ids: string[]): void;
  runAll(): void;
  interrupt(): void;
  restart(): void;
  insertCell(after: string | null, cellType: "code" | "markdown", source?: string): Promise<string>;
  deleteCell(id: string): void;
  undo(): void;
  redo(): void;
  restoreCell(id: string): void;
  dismissDeleted(): void;
  moveCell(id: string, offset: number): void;
  resolveAgentEdit(id: string, keep: boolean): void;
  complete(code: string, cursor: number): Promise<{ matches: string[]; types: string[]; start: number; end: number }>;
  inspect(code: string, cursor: number): Promise<{ found: boolean; text: string }>;
  getSolution(exercise: string): Promise<string | null>;
  chat(text: string, focused: string | null): void;
  stopAgent(): void;
  resetAgent(): void;
}

/** How long to wait after the last keystroke before sending an edit to the server. */
const EDIT_DEBOUNCE_MS = 250;

export function useNotebook(onAgentTouch: (cellId: string) => void): [State, Actions] {
  const [state, dispatch] = useReducer(reducer, initialState);
  const connection = useRef<Connection | null>(null);
  const pendingEdits = useRef(new Map<string, { timer: number; source: string }>());
  const touch = useRef(onAgentTouch);
  touch.current = onAgentTouch;

  useEffect(() => {
    connection.current = new Connection(
      (event) => {
        if (event.type === "cell_source" && event.actor === "agent") {
          // The agent's version wins over an edit we have not sent yet.
          const pending = pendingEdits.current.get(event.id);
          if (pending) clearTimeout(pending.timer);
          pendingEdits.current.delete(event.id);
          touch.current(event.id);
        }
        if (event.type === "cell_state" && event.run_by === "agent" && event.status === "running") touch.current(event.id);
        if (event.type === "cell_inserted" && event.actor === "agent") touch.current(event.id);
        dispatch(event);
      },
      (connected) => dispatch({ type: "connected", connected }),
    );
  }, []);

  const actions = useMemo<Actions>(() => {
    const send = (op: string, payload: object = {}) => connection.current?.send(op, payload);
    const request = (op: string, payload: object = {}) => connection.current!.request(op, payload);

    /** Send any debounced edit right away, e.g. before running the cell. */
    const flush = (id: string) => {
      const pending = pendingEdits.current.get(id);
      if (!pending) return;
      clearTimeout(pending.timer);
      pendingEdits.current.delete(id);
      send("set_source", { id, source: pending.source });
    };
    const flushAll = () => [...pendingEdits.current.keys()].forEach(flush);

    return {
      editSource(id, source) {
        dispatch({ type: "local_source", id, source });
        const previous = pendingEdits.current.get(id);
        if (previous) clearTimeout(previous.timer);
        const timer = window.setTimeout(() => flush(id), EDIT_DEBOUNCE_MS);
        pendingEdits.current.set(id, { timer, source });
      },
      run(ids) {
        ids.forEach(flush);
        send("run", { ids });
      },
      runAll() {
        flushAll();
        send("run_all");
      },
      interrupt: () => send("interrupt"),
      restart: () => send("restart"),
      insertCell: async (after, cellType, source = "") =>
        (await request("insert_cell", { after, cell_type: cellType, source })).id,
      deleteCell: (id) => send("delete_cell", { id }),
      undo() {
        flushAll(); // so the step being undone includes what was just typed
        send("undo");
      },
      redo() {
        flushAll();
        send("redo");
      },
      restoreCell(id) {
        send("restore_cell", { id });
        dispatch({ type: "dismiss_deleted" });
      },
      dismissDeleted: () => dispatch({ type: "dismiss_deleted" }),
      moveCell: (id, offset) => send("move_cell", { id, offset }),
      resolveAgentEdit: (id, keep) => send("resolve_agent_edit", { id, keep }),
      complete: (code, cursor) => request("complete", { code, cursor }),
      inspect: (code, cursor) => request("inspect", { code, cursor }),
      getSolution: async (exercise) => (await request("get_solution", { exercise })).source ?? null,
      chat(text, focused) {
        flushAll(); // make sure the agent sees what is on screen
        send("chat", { text, focused });
      },
      stopAgent: () => send("agent_interrupt"),
      resetAgent: () => send("agent_reset"),
    };
  }, []);

  return [state, actions];
}
