// App shell: top bar, the notebook column, and the assistant panel.

import { Fragment, useCallback, useEffect, useRef, useState } from "react";
import { AddCell, CellView } from "./CellView";
import { ChatPanel } from "./ChatPanel";
import { Icon } from "./icons";
import { useNotebook } from "./store";

const KERNEL_LABELS = { starting: "Starting", idle: "Idle", busy: "Running", restarting: "Restarting" };

function cellElement(id: string): HTMLElement | null {
  return document.querySelector(`[data-cell-id="${id}"]`);
}

/** Scroll a cell into view; "nearest" avoids moving the page when it is already visible. */
function scrollToCell(id: string, block: ScrollLogicalPosition = "nearest") {
  // Wait a frame so a cell that was just inserted exists in the DOM.
  requestAnimationFrame(() => cellElement(id)?.scrollIntoView({ behavior: "smooth", block }));
}

function focusEditor(id: string) {
  requestAnimationFrame(() => cellElement(id)?.querySelector<HTMLElement>(".cm-content")?.focus());
}

export function App() {
  const [focusedId, setFocusedId] = useState<string | null>(null);
  const [flashId, setFlashId] = useState<string | null>(null);
  const [followAgent, setFollowAgent] = useState(true);
  const [chatOpen, setChatOpen] = useState(true);
  const [chatFocusRequest, setChatFocusRequest] = useState(0);
  const follow = useRef(followAgent);
  follow.current = followAgent;
  const flashTimer = useRef(0);

  // Called whenever the agent edits, inserts, or starts running a cell.
  const onAgentTouch = useCallback((id: string) => {
    setFlashId(id);
    clearTimeout(flashTimer.current);
    flashTimer.current = window.setTimeout(() => setFlashId(null), 1800);
    if (follow.current) scrollToCell(id);
  }, []);

  const [state, actions] = useNotebook(onAgentTouch);
  const cells = useRef(state.cells);
  cells.current = state.cells;

  useEffect(() => {
    if (state.name) document.title = state.name;
  }, [state.name]);

  /** Shift+Enter: run this cell and move to the next code cell (creating one at the end). */
  const runAndAdvance = useCallback(
    async (id: string) => {
      actions.run([id]);
      const index = cells.current.findIndex((cell) => cell.id === id);
      const next = cells.current.slice(index + 1).find((cell) => cell.cell_type === "code");
      const nextId = next?.id ?? (await actions.insertCell(null, "code"));
      setFocusedId(nextId);
      scrollToCell(nextId);
      // A newly inserted cell needs a moment to render before it can take focus.
      setTimeout(() => focusEditor(nextId), next ? 0 : 80);
    },
    [actions],
  );

  const runAbove = useCallback(
    (id: string) => {
      const index = cells.current.findIndex((cell) => cell.id === id);
      actions.run(cells.current.slice(0, index).filter((cell) => cell.cell_type === "code").map((cell) => cell.id));
    },
    [actions],
  );

  // Ctrl/Cmd+Z outside a text field undoes the last notebook change (inside an
  // editor it keeps its usual meaning: undo typing in that editor).
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (!(event.ctrlKey || event.metaKey) || event.key.toLowerCase() !== "z") return;
      if ((event.target as HTMLElement).closest(".cm-editor, textarea, input")) return;
      event.preventDefault();
      if (event.shiftKey) actions.redo();
      else actions.undo();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [actions]);

  /** Send a prompt about a cell, or (with an empty prompt) just open the chat with that cell as context. */
  const ask = useCallback(
    (prompt: string, cellId: string) => {
      setFocusedId(cellId);
      setChatOpen(true);
      if (prompt) actions.chat(prompt, cellId);
      else setChatFocusRequest((n) => n + 1);
    },
    [actions],
  );

  const addCell = async (after: string | null, cellType: "code" | "markdown") => {
    const id = await actions.insertCell(after, cellType);
    setFocusedId(id);
    setTimeout(() => focusEditor(id), 80);
  };

  const jumpToCell = (id: string) => {
    setFocusedId(id);
    setFlashId(id);
    clearTimeout(flashTimer.current);
    flashTimer.current = window.setTimeout(() => setFlashId(null), 1800);
    // Align the top of the cell, so the review bar of a long cell is in view.
    scrollToCell(id, "start");
  };

  // The "deleted" toast goes away on its own after a while.
  useEffect(() => {
    if (!state.lastDeleted) return;
    const timer = window.setTimeout(actions.dismissDeleted, 12000);
    return () => clearTimeout(timer);
  }, [state.lastDeleted, actions]);

  const busy = state.kernelStatus === "busy";
  const pendingReviews = state.cells.filter((cell) => cell.agent_baseline !== null);

  return (
    <>
      <header className="topbar">
        <span className="title">{state.name.replace(/\.py$/, "").replace(/_/g, " ")}</span>
        <span className={`kernel ${state.kernelStatus}`} title="Python kernel status">
          <span className="dot" /> {KERNEL_LABELS[state.kernelStatus]}
        </span>
        {state.savedAt && <span className="saved">Saved</span>}
        <button className="icon-button" title="Undo the last change to the notebook (Ctrl+Z)" disabled={!state.canUndo} onClick={actions.undo}>
          <Icon name="undo" size={15} />
        </button>
        <button className="icon-button" title="Redo (Ctrl+Shift+Z)" disabled={!state.canRedo} onClick={actions.redo}>
          <Icon name="redo" size={15} />
        </button>
        <span className="spacer" />
        {pendingReviews.length > 0 && (
          <button
            className="review-count"
            title="Cells with assistant edits you have not kept or reverted yet. Click to jump to the next one."
            onClick={() => {
              // Cycle through the pending cells, starting after the focused one.
              const after = pendingReviews.findIndex((cell) => cell.id === focusedId);
              jumpToCell(pendingReviews[(after + 1) % pendingReviews.length].id);
            }}
          >
            <Icon name="sparkle" size={13} /> {pendingReviews.length} to review
          </button>
        )}
        {pendingReviews.length > 1 && (
          <button
            className="link review-all"
            title="Accept every pending assistant edit"
            onClick={() => pendingReviews.forEach((cell) => actions.resolveAgentEdit(cell.id, true))}
          >
            <Icon name="check" size={13} /> Keep all
          </button>
        )}
        {busy ? (
          <button className="button" onClick={actions.interrupt}>
            <Icon name="stop" size={13} filled /> Interrupt
          </button>
        ) : (
          <button className="button" onClick={actions.runAll}>
            <Icon name="playAll" size={13} filled /> Run all
          </button>
        )}
        <button className="button" onClick={actions.restart} title="Restart the kernel and clear all outputs">
          <Icon name="restart" size={14} /> Restart
        </button>
        <button className={`button ${chatOpen ? "active" : ""}`} onClick={() => setChatOpen(!chatOpen)} title="Show or hide the assistant">
          <Icon name="sparkle" size={14} /> Assistant
        </button>
      </header>

      {state.loaded && !state.connected && <div className="banner">Connection to the notebook server lost. Reconnecting…</div>}

      <div className="workspace">
        <main className="notebook-scroll">
          <div className="notebook">
            <AddCell onAdd={(type) => addCell("", type)} />
            {state.cells.map((cell, index) => (
              <Fragment key={cell.id}>
                <CellView
                  cell={cell}
                  focused={cell.id === focusedId}
                  flash={cell.id === flashId}
                  diagnostics={state.diagnostics[cell.id]}
                  actions={actions}
                  isFirst={index === 0}
                  isLast={index === state.cells.length - 1}
                  onFocus={setFocusedId}
                  onRunAndAdvance={runAndAdvance}
                  onRunAbove={runAbove}
                  onAsk={ask}
                />
                <AddCell onAdd={(type) => addCell(cell.id, type)} />
              </Fragment>
            ))}
          </div>
          {state.lastDeleted && (
            <div className="toast">
              {state.lastDeleted.actor === "agent" ? "The assistant deleted" : "Deleted"} cell {state.lastDeleted.id}
              <button className="link" onClick={() => actions.restoreCell(state.lastDeleted!.id)}>
                <Icon name="undo" size={14} /> Undo
              </button>
              <button className="link" onClick={actions.dismissDeleted} title="Dismiss">
                <Icon name="x" size={13} />
              </button>
            </div>
          )}
        </main>

        {chatOpen && (
          <ChatPanel
            chat={state.chat}
            running={state.agentRunning}
            focusedCell={state.cells.some((cell) => cell.id === focusedId) ? focusedId : null}
            followAgent={followAgent}
            focusRequest={chatFocusRequest}
            onFollowAgent={setFollowAgent}
            onSend={(text) => actions.chat(text, focusedId)}
            onStop={actions.stopAgent}
            onReset={actions.resetAgent}
            onCellRef={jumpToCell}
          />
        )}
      </div>
    </>
  );
}
